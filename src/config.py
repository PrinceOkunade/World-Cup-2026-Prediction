"""Central configuration: 2026 groups, hosts, paths, seeds."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

for _p in (DATA_RAW, DATA_PROC, MODELS_DIR, REPORTS_DIR):
    _p.mkdir(parents=True, exist_ok=True)

SEED = 42

# 2026 FIFA World Cup final draw (Dec 5, 2025, Kennedy Center, Washington D.C.)
GROUPS: dict[str, list[str]] = {
    "A": ["Mexico", "South Africa", "South Korea", "Czech Republic"],
    "B": ["Canada", "Bosnia and Herzegovina", "Qatar", "Switzerland"],
    "C": ["Brazil", "Morocco", "Haiti", "Scotland"],
    "D": ["United States", "Paraguay", "Australia", "Turkey"],
    "E": ["Germany", "Curacao", "Ivory Coast", "Ecuador"],
    "F": ["Netherlands", "Japan", "Sweden", "Tunisia"],
    "G": ["Belgium", "Egypt", "Iran", "New Zealand"],
    "H": ["Spain", "Cape Verde", "Saudi Arabia", "Uruguay"],
    "I": ["France", "Senegal", "Iraq", "Norway"],
    "J": ["Argentina", "Algeria", "Austria", "Jordan"],
    "K": ["Portugal", "DR Congo", "Uzbekistan", "Colombia"],
    "L": ["England", "Croatia", "Ghana", "Panama"],
}

HOST_NATIONS = {"United States", "Canada", "Mexico"}

# Name aliases to normalize between Kaggle / FIFA / Transfermarkt naming conventions.
TEAM_ALIASES: dict[str, str] = {
    "USA": "United States",
    "United States of America": "United States",
    "Korea Republic": "South Korea",
    "Republic of Korea": "South Korea",
    "Korea, South": "South Korea",
    "Iran (Islamic Republic of)": "Iran",
    "IR Iran": "Iran",
    "Czechia": "Czech Republic",
    "Türkiye": "Turkey",
    "Turkiye": "Turkey",
    "Ivory Coast": "Ivory Coast",
    "Côte d'Ivoire": "Ivory Coast",
    "Cote d'Ivoire": "Ivory Coast",
    "Curaçao": "Curacao",
    "Bosnia-Herzegovina": "Bosnia and Herzegovina",
    "Bosnia & Herzegovina": "Bosnia and Herzegovina",
    "DR Congo": "DR Congo",
    "Congo DR": "DR Congo",
    "DR Congo (Kinshasa)": "DR Congo",
    "Democratic Republic of the Congo": "DR Congo",
    "Cape Verde Islands": "Cape Verde",
    "Cabo Verde": "Cape Verde",
}


def normalize_team(name: str) -> str:
    if not isinstance(name, str):
        return name
    return TEAM_ALIASES.get(name.strip(), name.strip())


CONFEDERATION: dict[str, str] = {
    # UEFA
    "Spain": "UEFA", "France": "UEFA", "England": "UEFA", "Germany": "UEFA",
    "Portugal": "UEFA", "Netherlands": "UEFA", "Belgium": "UEFA",
    "Croatia": "UEFA", "Switzerland": "UEFA", "Austria": "UEFA",
    "Czech Republic": "UEFA", "Norway": "UEFA", "Sweden": "UEFA",
    "Turkey": "UEFA", "Scotland": "UEFA", "Bosnia and Herzegovina": "UEFA",
    # CONMEBOL
    "Brazil": "CONMEBOL", "Argentina": "CONMEBOL", "Uruguay": "CONMEBOL",
    "Colombia": "CONMEBOL", "Ecuador": "CONMEBOL", "Paraguay": "CONMEBOL",
    "Bolivia": "CONMEBOL",
    # CONCACAF
    "United States": "CONCACAF", "Canada": "CONCACAF", "Mexico": "CONCACAF",
    "Panama": "CONCACAF", "Haiti": "CONCACAF", "Curacao": "CONCACAF",
    # AFC
    "Japan": "AFC", "South Korea": "AFC", "Iran": "AFC", "Australia": "AFC",
    "Saudi Arabia": "AFC", "Qatar": "AFC", "Uzbekistan": "AFC",
    "Jordan": "AFC", "Iraq": "AFC",
    # CAF
    "Morocco": "CAF", "Senegal": "CAF", "Egypt": "CAF", "Tunisia": "CAF",
    "Algeria": "CAF", "Ivory Coast": "CAF", "Ghana": "CAF",
    "Cape Verde": "CAF", "South Africa": "CAF", "DR Congo": "CAF",
    # OFC
    "New Zealand": "OFC",
}

# Host venue country per simulated match is handled in bracket mapping.
# For the Monte Carlo sim we tag group/R32 games by their host country
# (USA for most, with some in MEX/CAN). In practice we flag any match
# played in a team's home country as "home advantage" for that team.
# The published schedule is approximated: group hosts follow the FIFA
# 2026 host-city allocation — Group A = Mexico, Group B = Canada, most
# others = USA. This is used purely for the venue feature.
GROUP_HOST_COUNTRY: dict[str, str] = {
    "A": "Mexico",
    "B": "Canada",
    "C": "United States",
    "D": "United States",
    "E": "United States",
    "F": "United States",
    "G": "Canada",
    "H": "United States",
    "I": "United States",
    "J": "United States",
    "K": "United States",
    "L": "United States",
}

# Round of 32 seeding template for the 2026 48-team format.
# Winners (1A..1L), runners-up (2A..2L) and 8 best third-placed teams
# (3W..3D where W..D label the 8 qualifying groups) map into a fixed
# bracket. We use the bracket published by FIFA / referenced in the
# schedule. The exact opponent for each "3X" slot depends on WHICH
# groups the 8 best thirds came from; the mapping below follows the
# FIFA "Round of 32 third-placed teams table" used at the 2024 Euro
# (similar mechanism) and published for 2026.
#
# Each entry below is (round_label, [(slot_a, slot_b), ...]).
# Slots are strings like "1A", "2B", "3G" — resolved at simulation time.
ROUND_OF_32_PAIRS: list[tuple[str, str]] = [
    # Top half
    ("1A", "3C/D/E/I"),   # M73
    ("1C", "3A/B/F/L"),   # M74
    ("2B", "2F"),          # M75
    ("1E", "2I"),          # M76
    ("1D", "2H"),          # M77
    ("1J", "3B/F/H/K"),   # M78
    ("2A", "2C"),          # M79
    ("1G", "3D/E/H/L"),   # M80
    # Bottom half
    ("1B", "3A/E/I/L"),   # M81
    ("1F", "3A/B/C/K"),   # M82
    ("2D", "2E"),          # M83
    ("1L", "2G"),          # M84
    ("1K", "2J"),          # M85
    ("1I", "3B/E/F/J"),   # M86
    ("2K", "2L"),          # M87
    ("1H", "3C/F/I/J"),   # M88
]
# NOTE: The combination-to-group mapping for the 8 best thirds mirrors
# the UEFA Euro format scaled to 12 groups. `simulate/group_stage.py`
# implements a lookup table from the actual set of qualifying groups
# to slot assignments.

# Weight per competition type for training (used to upweight tournament matches).
TOURNAMENT_WEIGHT: dict[str, float] = {
    "friendly": 0.3,
    "fifa world cup qualification": 1.5,
    "fifa world cup": 2.5,
    "uefa euro": 2.0,
    "uefa euro qualification": 1.2,
    "copa america": 2.0,
    "african cup of nations": 1.8,
    "afc asian cup": 1.6,
    "concacaf nations league": 1.2,
    "uefa nations league": 1.4,
    "gold cup": 1.4,
    "confederations cup": 1.6,
}


def tournament_weight(name: str) -> float:
    if not isinstance(name, str):
        return 1.0
    return TOURNAMENT_WEIGHT.get(name.strip().lower(), 1.0)
