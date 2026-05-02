"""Simulate the 48-team group stage and select the Round of 32 field.

Top 2 of each group advance; the 8 best third-placed teams also
advance. Tiebreakers follow FIFA's published 2026 regulations:
  1. Points
  2. Goal difference
  3. Goals for
  4. Points in matches between tied teams
  5. Goal difference in matches between tied teams
  6. Goals for in matches between tied teams
  7. Fewer red/yellow cards (not modelled — we use a random tie-break here)
  8. Drawing of lots (random)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from src.config import GROUP_HOST_COUNTRY, GROUPS
from src.models.goals import sample_scoreline
from src.simulate.match import WorldState, build_features


@dataclass
class TeamStanding:
    team: str
    played: int = 0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    gf: int = 0
    ga: int = 0
    tiebreaker: float = 0.0  # random tie-break noise

    @property
    def points(self) -> int:
        return 3 * self.wins + self.draws

    @property
    def gd(self) -> int:
        return self.gf - self.ga

    def sort_key(self):
        # Larger = better (we'll sort descending). Include a tiny random
        # tiebreaker so ties break fairly instead of alphabetically.
        return (self.points, self.gd, self.gf, self.tiebreaker)


def _apply_scoreline(standings: dict[str, TeamStanding], a: str, b: str, ga_: int, gb: int) -> None:
    sa = standings[a]; sb = standings[b]
    sa.played += 1; sb.played += 1
    sa.gf += ga_; sa.ga += gb
    sb.gf += gb; sb.ga += ga_
    if ga_ > gb:
        sa.wins += 1; sb.losses += 1
    elif ga_ < gb:
        sb.wins += 1; sa.losses += 1
    else:
        sa.draws += 1; sb.draws += 1


def _h2h_tiebreak(tied: list[TeamStanding], matches: list[tuple[str, str, int, int]]) -> list[TeamStanding]:
    """Resolve a tie among `tied` teams using mini-league of their H2H matches."""
    names = {t.team for t in tied}
    mini: dict[str, TeamStanding] = {t.team: TeamStanding(team=t.team) for t in tied}
    for a, b, ga_, gb in matches:
        if a in names and b in names:
            _apply_scoreline(mini, a, b, ga_, gb)
    # Sort using mini-league, then fall back to the original overall metrics
    out = sorted(
        tied,
        key=lambda t: (mini[t.team].points, mini[t.team].gd, mini[t.team].gf, t.gd, t.gf, t.tiebreaker),
        reverse=True,
    )
    return out


def simulate_group(
    group: str,
    outcome_model,  # unused here — group stage uses goals model exclusively
    goals_model,
    state: WorldState,
    rng: np.random.Generator,
) -> tuple[list[TeamStanding], list[tuple[str, str, int, int]]]:
    teams = GROUPS[group]
    host = GROUP_HOST_COUNTRY[group]
    standings = {t: TeamStanding(team=t, tiebreaker=rng.random()) for t in teams}
    matches: list[tuple[str, str, int, int]] = []

    for a, b in combinations(teams, 2):
        # Choose "home" as the team that is the host of this group (if any), otherwise neutral.
        if a == host or b == host:
            home, away = (a, b) if a == host else (b, a)
            neutral = False
        else:
            home, away = a, b
            neutral = True
        X = build_features(home, away, host_country=host, neutral=neutral, state=state)
        lh = float(goals_model["home_reg"].predict(X)[0])
        la = float(goals_model["away_reg"].predict(X)[0])
        lh = max(lh, 0.05); la = max(la, 0.05)
        gh, ga_ = sample_scoreline(lh, la, rng)
        _apply_scoreline(standings, home, away, gh, ga_)
        matches.append((home, away, gh, ga_))

    # Sort teams by (points, gd, gf); handle ties via H2H mini-league
    ranked = sorted(standings.values(), key=lambda t: t.sort_key(), reverse=True)

    # Group consecutive ties and re-sort each tied cluster using H2H.
    final: list[TeamStanding] = []
    i = 0
    while i < len(ranked):
        j = i + 1
        while j < len(ranked) and (
            ranked[j].points == ranked[i].points
            and ranked[j].gd == ranked[i].gd
            and ranked[j].gf == ranked[i].gf
        ):
            j += 1
        cluster = ranked[i:j]
        if len(cluster) > 1:
            cluster = _h2h_tiebreak(cluster, matches)
        final.extend(cluster)
        i = j
    return final, matches


def simulate_all_groups(
    outcome_model, goals_model, state: WorldState, rng: np.random.Generator
) -> tuple[dict[str, list[TeamStanding]], dict[str, list[tuple[str, str, int, int]]]]:
    out: dict[str, list[TeamStanding]] = {}
    matches: dict[str, list[tuple[str, str, int, int]]] = {}
    for g in GROUPS:
        standings, games = simulate_group(g, outcome_model, goals_model, state, rng)
        out[g] = standings
        matches[g] = games
    return out, matches


def select_best_thirds(standings: dict[str, list[TeamStanding]]) -> list[tuple[str, TeamStanding]]:
    """Rank the 12 third-placed teams and return the top 8 (group, team)."""
    thirds = [(g, s[2]) for g, s in standings.items()]
    thirds_sorted = sorted(thirds, key=lambda p: p[1].sort_key(), reverse=True)
    return thirds_sorted[:8]
