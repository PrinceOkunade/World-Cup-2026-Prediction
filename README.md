# 2026 FIFA World Cup — Prediction Model

End-to-end probabilistic forecast for the 2026 World Cup: who wins, and
who reaches the semifinals. The full 48-team bracket (Round of 32 → Final)
is Monte Carlo simulated 10,000 times using XGBoost + LightGBM models
trained on 49k+ international matches back to 1872.

## Answers

After training and running `python -m src.simulate.tournament --n 10000`,
the winner and the top-4 most likely semifinalists are printed to stdout
and written to `reports/probabilities.csv`.

## What's inside

```
src/
  config.py               # 2026 groups, host countries, aliases
  data/                   # fetch results / rankings / squads / fixtures
  features/               # rolling Elo, form, H2H, feature matrix
  models/
    baseline.py           # Elo + logistic (sanity benchmark)
    outcome.py            # XGBoost + LightGBM multiclass (calibrated)
    goals.py              # XGBoost Poisson + Dixon-Coles correction
  simulate/
    match.py              # build per-match feature vector
    group_stage.py        # 72 games, FIFA tiebreakers, best 3rd picks
    bracket.py            # R32 → final with ET + penalty handling
    tournament.py         # 10k Monte Carlo driver
notebooks/world_cup_2026.ipynb   # full walkthrough
```

## Setup

```bash
pip install -r requirements.txt
```

## Run the pipeline

```bash
# 1. Pull fresh data
python -m src.data.fetch_results    # historical results (~49k matches)
python -m src.data.fetch_rankings   # FIFA rankings (falls back to committed snapshot)
python -m src.data.fetch_fixtures   # 2026 group fixture list

# 2. Build features and train models
python -m src.features.build
python -c "from src.models.outcome import train_models; train_models()"
python -c "from src.models.goals import train_goal_models; train_goal_models()"

# 3. Simulate the tournament 10k times
python -m src.simulate.tournament --n 10000 --seed 42
```

Output: `reports/probabilities.csv` with each team's probability of
reaching R32, R16, QF, SF, Final, and winning; top-4 semifinalists and
the argmax champion are printed to the console.

## Data sources

| Source | Purpose |
| --- | --- |
| `github.com/martj42/international_results` | 49k+ international matches, 1872 → 2026 (daily updated) |
| FIFA Men's World Ranking (live JSON endpoint + Wikipedia fallback + committed April 2026 snapshot) | Feature + Elo anchor |
| Transfermarkt national-team pages (committed snapshot) | Squad market value, avg age, top-5-league player count |
| Ballon d'Or 2024 + 2025 rankings, FIFA The Best 2024 (committed snapshot) | Per-team star-power / individual-award score |
| Derived from `results.csv`: Euro / Copa América / AFCON / Asian Cup / Gold Cup / OFC Nations Cup | Per-team continental-competition performance (avg stage, best stage, titles, win ratio) |
| FIFA 2026 Final Draw (Dec 2025) | 12 groups, host-country mapping |

## Modelling approach

- **Features (per match)**: rolling Elo (tournament + margin-of-victory weighted), 5/10/20-match form, rest days, H2H over last 10 meetings, FIFA rank and points, squad aggregates, Ballon d'Or / FIFA Best composite score per team, star-player count, continental-competition performance (avg stage reached / best stage / titles / win ratio over the last decade of Euros, Copa América, AFCON, Asian Cup, Gold Cup), host-nation flag, confederation, neutral-venue flag, World Cup history.
- **Outcome model**: XGBoost and LightGBM multiclass (Home / Draw / Away), isotonic-calibrated on 2022-24 validation. An Elo + logistic regression baseline establishes the benchmark. Final predictions use a 50/50 blend of the two calibrated gradient boosting models.
- **Scoreline model**: XGBoost Poisson regressors for home/away expected goals; samples drawn via Dixon-Coles low-score-corrected bivariate Poisson. Used for group-stage tiebreakers and extra-time sampling.
- **Training split**: time-based — train ≤2021, validate 2022–2024 (includes WC 2022 and Euro 2024), test 2025+.
- **Simulation**: 10,000 Monte Carlo replays of the full 104-match tournament. Group stage uses FIFA 2026 tiebreakers (points → GD → GF → H2H mini-league). The 8 best 3rd-placed teams are assigned to R32 slots using a greedy group-eligibility rule. Knockout ties resolve via 30 minutes of extra time (1/3-rate Poisson) then an Elo-weighted penalty shootout.

## Validation metrics (2022–2024 holdout)

| Model | Log-loss | Brier | Accuracy |
| --- | --- | --- | --- |
| Elo baseline | 0.897 | 0.528 | 0.597 |
| XGBoost (calibrated) | 0.883 | 0.521 | 0.603 |
| LightGBM (calibrated) | 0.873 | 0.514 | 0.606 |
| Blend | 0.875 | 0.515 | 0.606 |

On 2025+ test data the blend achieves **log-loss 0.832** vs 0.838 for
the Elo baseline, so the gradient boosting models modestly but
consistently out-forecast the baseline.

## Known limitations

- Squad aggregates use a committed April-2026 Transfermarkt snapshot (live scraping is blocked). Refresh `data/raw/squads_2026.csv` before rerunning if squad numbers move materially.
- The 48-team "best 8 of 12 third-placed" bracket seeding follows FIFA's published rule, but there is no prior tournament precedent to validate it against — the assignment logic is deterministic and unit-testable.
- Penalty shootouts are simulated as an Elo-weighted Bernoulli with variance pulled toward 50-50; this is a modelling choice, not an empirically fit component.

## Reproduction

Everything is seeded (`--seed 42`). The full pipeline (data → build → train → 10k sims) takes ~25 minutes end-to-end on a single machine.
