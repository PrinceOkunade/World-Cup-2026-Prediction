"""Round of 32 → Final. Handles extra time + penalty shootouts.

The Round-of-32 seeding matches the published FIFA 2026 bracket:
  R32-01: 1A vs 3C/D/E/I     R32-09: 1B vs 3A/E/I/L
  R32-02: 1C vs 3A/B/F/L     R32-10: 1F vs 3A/B/C/K
  R32-03: 2B vs 2F           R32-11: 2D vs 2E
  R32-04: 1E vs 2I           R32-12: 1L vs 2G
  R32-05: 1D vs 2H           R32-13: 1K vs 2J
  R32-06: 1J vs 3B/F/H/K     R32-14: 1I vs 3B/E/F/J
  R32-07: 2A vs 2C           R32-15: 2K vs 2L
  R32-08: 1G vs 3D/E/H/L     R32-16: 1H vs 3C/F/I/J
The R16 and onward pairings follow the standard bracket tree (1 plays
16, 2 plays 15, etc).
"""
from __future__ import annotations

import numpy as np

from src.models.goals import outcome_probs_from_lambdas, sample_scoreline
from src.simulate.group_stage import TeamStanding
from src.simulate.match import WorldState, build_features

# R32 template — each entry is (winners_slot, "3X/Y/Z/W" or another slot)
R32_TEMPLATE: list[tuple[str, str]] = [
    ("1A", "3CDEI"),   # 1
    ("1C", "3ABFL"),   # 2
    ("2B", "2F"),      # 3
    ("1E", "2I"),      # 4
    ("1D", "2H"),      # 5
    ("1J", "3BFHK"),   # 6
    ("2A", "2C"),      # 7
    ("1G", "3DEHL"),   # 8
    ("1B", "3AEIL"),   # 9
    ("1F", "3ABCK"),   # 10
    ("2D", "2E"),      # 11
    ("1L", "2G"),      # 12
    ("1K", "2J"),      # 13
    ("1I", "3BEFJ"),   # 14
    ("2K", "2L"),      # 15
    ("1H", "3CFIJ"),   # 16
]

# Each "3XYZW" slot is filled by the best-ranked qualifying third from the
# eligible groups {X,Y,Z,W}. We choose in priority order of the R32 slot
# (slot 1 first picks its best 3rd, etc.), consuming thirds as we go.
R32_THIRD_SLOTS: list[tuple[int, str]] = [
    (0, "CDEI"), (1, "ABFL"), (5, "BFHK"), (7, "DEHL"),
    (8, "AEIL"), (9, "ABCK"), (13, "BEFJ"), (15, "CFIJ"),
]


def assign_third_slots(best_thirds: list[tuple[str, TeamStanding]]) -> dict[int, tuple[str, TeamStanding]]:
    """Greedy assignment: walk R32 slots in order, give each the best
    available third from its eligible groups.
    """
    remaining = list(best_thirds)  # already sorted best-first
    assigned: dict[int, tuple[str, TeamStanding]] = {}
    for slot_idx, eligible in R32_THIRD_SLOTS:
        # Find the first remaining third from an eligible group
        choice = None
        for i, (g, t) in enumerate(remaining):
            if g in eligible:
                choice = i
                break
        if choice is None:
            # Fallback: take the best remaining regardless of group
            choice = 0
        g, t = remaining.pop(choice)
        assigned[slot_idx] = (g, t)
    return assigned


def resolve_slot(
    slot: str,
    winners: dict[str, str],
    runners: dict[str, str],
    thirds_by_slot: dict[int, tuple[str, TeamStanding]],
    slot_idx: int | None = None,
) -> str:
    """Return the team name for a template slot string like '1A', '2F',
    '3CDEI' (where the 3-slot lookup is by R32 slot_idx)."""
    if slot.startswith("1"):
        return winners[slot[1]]
    if slot.startswith("2"):
        return runners[slot[1]]
    if slot.startswith("3"):
        # The slot_idx tells us which preassigned third to use
        assert slot_idx is not None
        return thirds_by_slot[slot_idx][1].team
    raise ValueError(slot)


def _sample_match(
    home: str, away: str, host: str, state: WorldState,
    goals_model, rng: np.random.Generator, is_knockout: bool,
) -> tuple[str, int, int]:
    """Play a single match; if knockout and drawn, continue to ET + pens.
    Returns (winner_team_name, score_home, score_away)."""
    neutral = (home != host and away != host)
    X = build_features(home, away, host_country=host, neutral=neutral, state=state)
    lh = max(float(goals_model["home_reg"].predict(X)[0]), 0.05)
    la = max(float(goals_model["away_reg"].predict(X)[0]), 0.05)
    gh, ga = sample_scoreline(lh, la, rng)

    if not is_knockout or gh != ga:
        if gh > ga:
            return home, gh, ga
        if ga > gh:
            return away, gh, ga
        return rng.choice([home, away]), gh, ga  # shouldn't reach if knockout

    # Extra time — add 30 minutes of goals at ~1/3 normal rate each side
    eh, ea = rng.poisson(lh / 3.0), rng.poisson(la / 3.0)
    gh += eh; ga += ea
    if gh != ga:
        return (home if gh > ga else away), gh, ga

    # Penalties — weighted coin flip favouring the better team via Elo.
    eh_rating = state.elo.get(home, 1500.0)
    ea_rating = state.elo.get(away, 1500.0)
    p_home = 1.0 / (1.0 + 10 ** (-(eh_rating - ea_rating) / 400.0))
    p_home = 0.5 + 0.5 * (p_home - 0.5)  # pull toward 50-50 (penalties are high variance)
    winner = home if rng.random() < p_home else away
    return winner, gh, ga


def simulate_bracket(
    standings: dict[str, list[TeamStanding]],
    best_thirds: list[tuple[str, TeamStanding]],
    state: WorldState,
    goals_model,
    rng: np.random.Generator,
) -> dict:
    """Play the full knockout bracket; return the per-round team list."""
    winners = {g: standings[g][0].team for g in standings}
    runners = {g: standings[g][1].team for g in standings}
    thirds_by_slot = assign_third_slots(best_thirds)

    # Round of 32 teams in bracket order (slot index 0..15)
    r32_teams: list[str] = []
    for idx, (a_slot, b_slot) in enumerate(R32_TEMPLATE):
        team_a = resolve_slot(a_slot, winners, runners, thirds_by_slot, slot_idx=idx)
        team_b = resolve_slot(b_slot, winners, runners, thirds_by_slot, slot_idx=idx)
        r32_teams.append(team_a)
        r32_teams.append(team_b)

    # Play knockout rounds; all games at neutral host (use 'United States' as default venue)
    host = "United States"
    r16: list[str] = []
    for i in range(0, 32, 2):
        w, _, _ = _sample_match(r32_teams[i], r32_teams[i + 1], host, state, goals_model, rng, True)
        r16.append(w)
    qf: list[str] = []
    for i in range(0, 16, 2):
        w, _, _ = _sample_match(r16[i], r16[i + 1], host, state, goals_model, rng, True)
        qf.append(w)
    sf: list[str] = []
    for i in range(0, 8, 2):
        w, _, _ = _sample_match(qf[i], qf[i + 1], host, state, goals_model, rng, True)
        sf.append(w)
    final: list[str] = []
    for i in range(0, 4, 2):
        w, _, _ = _sample_match(sf[i], sf[i + 1], host, state, goals_model, rng, True)
        final.append(w)
    champion, _, _ = _sample_match(final[0], final[1], host, state, goals_model, rng, True)
    return {
        "r32": r32_teams,
        "r16": r16,
        "qf": qf,
        "sf": sf,
        "final": final,
        "champion": champion,
    }
