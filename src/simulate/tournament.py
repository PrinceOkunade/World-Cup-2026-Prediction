"""Monte-Carlo simulate the full 2026 World Cup N times.

For each simulation:
  1. Play all 72 group matches.
  2. Determine 12 group winners + runners-up + 8 best thirds.
  3. Play the 32-team knockout bracket (R32 → R16 → QF → SF → F → Winner).

Aggregates per-team probabilities across runs:
  - P(advance from group)
  - P(reach R16 / QF / SF / F / win)

Outputs `reports/probabilities.csv`, prints the predicted champion
and the 4 likeliest semifinalists.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.config import DATA_RAW, GROUPS, REPORTS_DIR, normalize_team
from src.data.fetch_player_awards import fetch as fetch_player_awards
from src.data.fetch_rankings import fetch as fetch_rankings
from src.data.fetch_squads import fetch as fetch_squads
from src.features.continental import compute_team_features as compute_continental_features
from src.features.elo import compute_elo_series
from src.models.goals import load_goals_model
from src.models.outcome import load_outcome_model
from src.simulate.bracket import simulate_bracket
from src.simulate.group_stage import select_best_thirds, simulate_all_groups
from src.simulate.match import build_world_state


def _load_results() -> pd.DataFrame:
    df = pd.read_csv(DATA_RAW / "results.csv")
    df["date"] = pd.to_datetime(df["date"])
    for col in ("home_team", "away_team"):
        df[col] = df[col].map(normalize_team)
    # Filter to matches actually played (have scores)
    df = df.dropna(subset=["home_score", "away_score"]).copy()
    return df.sort_values("date").reset_index(drop=True)


def run(n_sims: int = 10000, seed: int = 42, verbose: bool = True) -> pd.DataFrame:
    print("[tournament] loading models + data")
    outcome_model = load_outcome_model()
    goals_model = load_goals_model()

    results = _load_results()
    continental = compute_continental_features(results)
    results = compute_elo_series(results)
    rankings = fetch_rankings()
    squads = fetch_squads()
    awards = fetch_player_awards()

    ref_date = pd.Timestamp("2026-06-11")
    state = build_world_state(results, rankings, squads, awards, continental, ref_date)

    all_teams = sorted({t for ts in GROUPS.values() for t in ts})
    counts = {
        "group_top2": defaultdict(int),
        "r32": defaultdict(int),
        "r16": defaultdict(int),
        "qf": defaultdict(int),
        "sf": defaultdict(int),
        "final": defaultdict(int),
        "champion": defaultdict(int),
    }

    rng = np.random.default_rng(seed)
    t0 = time.time()
    iterator = range(n_sims)
    if verbose:
        iterator = tqdm(iterator, desc="simulations")
    for _ in iterator:
        standings, _ = simulate_all_groups(outcome_model, goals_model, state, rng)
        for g, s in standings.items():
            counts["group_top2"][s[0].team] += 1
            counts["group_top2"][s[1].team] += 1
        thirds = select_best_thirds(standings)
        bracket = simulate_bracket(standings, thirds, state, goals_model, rng)
        for t in bracket["r32"]:
            counts["r32"][t] += 1
        for t in bracket["r16"]:
            counts["r16"][t] += 1
        for t in bracket["qf"]:
            counts["qf"][t] += 1
        for t in bracket["sf"]:
            counts["sf"][t] += 1
        for t in bracket["final"]:
            counts["final"][t] += 1
        counts["champion"][bracket["champion"]] += 1

    rows = []
    for t in all_teams:
        rows.append({
            "team": t,
            "p_group_top2": counts["group_top2"][t] / n_sims,
            "p_r32": counts["r32"][t] / n_sims,
            "p_r16": counts["r16"][t] / n_sims,
            "p_qf": counts["qf"][t] / n_sims,
            "p_sf": counts["sf"][t] / n_sims,
            "p_final": counts["final"][t] / n_sims,
            "p_champion": counts["champion"][t] / n_sims,
        })
    df = pd.DataFrame(rows).sort_values("p_champion", ascending=False).reset_index(drop=True)
    out = REPORTS_DIR / "probabilities.csv"
    df.to_csv(out, index=False)

    dt = time.time() - t0
    print(f"[tournament] {n_sims} sims in {dt:.1f}s -> {out}")
    print()
    print("=== Top 8 by championship probability ===")
    print(df.head(8).to_string(index=False))
    print()
    print("=== Top 4 semifinal probability (predicted semifinalists) ===")
    sf_rank = df.sort_values("p_sf", ascending=False).head(4)
    print(sf_rank[["team", "p_sf", "p_champion"]].to_string(index=False))
    print()
    print(f"Predicted CHAMPION: {df.iloc[0]['team']} (p = {df.iloc[0]['p_champion']:.3f})")
    return df


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    run(n_sims=args.n, seed=args.seed)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[tournament] FAILED: {exc}", file=sys.stderr)
        raise
