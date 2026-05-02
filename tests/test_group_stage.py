"""Unit tests for the 48-team group stage / best-3rd selection logic."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.simulate.group_stage import TeamStanding, select_best_thirds


def _make_group(teams_points: dict[str, int]) -> list[TeamStanding]:
    out = []
    for team, pts in teams_points.items():
        wins = pts // 3
        draws = pts - wins * 3
        out.append(TeamStanding(
            team=team, played=3, wins=wins, draws=draws, losses=3 - wins - draws,
            gf=wins * 2, ga=0, tiebreaker=np.random.random(),
        ))
    return sorted(out, key=lambda t: t.sort_key(), reverse=True)


def test_best_thirds_selects_top_8_of_12():
    # 12 mock groups. The 3rd-placed team's points vary by group so we
    # can verify select_best_thirds picks the top 8 by points / GD / GF.
    # Thirds get 0..7 points across groups (legal — max is 9).
    third_pts = {
        "A": 7, "B": 6, "C": 5, "D": 5, "E": 4,
        "F": 4, "G": 3, "H": 3, "I": 2, "J": 1,
        "K": 1, "L": 0,
    }
    standings = {}
    for g, tp in third_pts.items():
        teams = _make_group({f"{g}1": 9, f"{g}2": 9, f"{g}3": tp, f"{g}4": 0})
        standings[g] = teams
    best_thirds = select_best_thirds(standings)
    assert len(best_thirds) == 8
    chosen_groups = {g for g, _ in best_thirds}
    # The 8 best thirds should come from the 8 groups with the highest
    # third-place points: A(7), B(6), C(5), D(5), E(4), F(4), and then
    # 2 of {G(3), H(3)} via the random tiebreaker.
    assert {"A", "B", "C", "D", "E", "F"}.issubset(chosen_groups)
    assert chosen_groups.issubset(set("ABCDEFGH"))
    assert best_thirds[0][0] == "A"


def test_standing_ordering_uses_points_then_gd_then_gf():
    a = TeamStanding(team="A", wins=2, draws=0, losses=1, gf=6, ga=3, tiebreaker=0.1)
    b = TeamStanding(team="B", wins=2, draws=0, losses=1, gf=5, ga=3, tiebreaker=0.9)
    c = TeamStanding(team="C", wins=2, draws=0, losses=1, gf=6, ga=4, tiebreaker=0.5)
    sorted_ = sorted([a, b, c], key=lambda t: t.sort_key(), reverse=True)
    # All 6 pts. A and C both have +3 GD; A has lower GA but same GF. B has +2 GD.
    # So ordering should be: A (+3 GD, 6 GF), C (+2 GD tied-GF... wait — A has GD +3 not C)
    # A: 6/3 -> +3   C: 6/4 -> +2   B: 5/3 -> +2
    # So A first, then between C and B (both +2 GD), C has 6 GF > B 5 GF -> C second, B third.
    assert [t.team for t in sorted_] == ["A", "C", "B"]


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
