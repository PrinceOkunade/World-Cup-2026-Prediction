"""Expected-goals model used to sample scorelines.

We train two XGBoost Poisson regressors — one predicting home goals,
one predicting away goals — on the same feature matrix. At simulation
time, sampled scorelines are drawn from independent Poissons (with an
optional Dixon-Coles low-score correction for 0-0/1-0/0-1/1-1).

Independent Poissons are a standard, sturdy approximation in football
analytics; the DC correction corrects the well-known under-prediction
of draws in small scorelines.
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import xgboost as xgb

from src.config import MODELS_DIR
from src.features.build import FEATURE_COLUMNS, build


RHO = -0.12  # Dixon-Coles dependence parameter; moderate pull toward draws


def _dc_matrix(lh: float, la: float, max_goals: int = 10) -> np.ndarray:
    """Joint P(home_goals, away_goals) table with DC low-score correction."""
    g = np.arange(max_goals + 1)
    # Log-poisson probabilities for stability on very small lambdas.
    from math import lgamma
    log_lh = np.log(max(lh, 1e-6)); log_la = np.log(max(la, 1e-6))
    ph = np.exp(g * log_lh - lh - np.array([lgamma(k + 1) for k in g]))
    pa = np.exp(g * log_la - la - np.array([lgamma(k + 1) for k in g]))
    m = np.outer(ph, pa)
    # DC correction on the 2x2 low-score block.
    tau = np.ones_like(m)
    tau[0, 0] = 1 - lh * la * RHO
    tau[0, 1] = 1 + lh * RHO
    tau[1, 0] = 1 + la * RHO
    tau[1, 1] = 1 - RHO
    m *= tau
    m = np.clip(m, 1e-12, None)
    m /= m.sum()
    return m


def sample_scoreline(lh: float, la: float, rng: np.random.Generator, max_goals: int = 10) -> tuple[int, int]:
    m = _dc_matrix(lh, la, max_goals)
    flat = m.ravel()
    idx = rng.choice(flat.size, p=flat)
    return divmod(idx, max_goals + 1)


def outcome_probs_from_lambdas(lh: float, la: float, max_goals: int = 10) -> tuple[float, float, float]:
    m = _dc_matrix(lh, la, max_goals)
    p_home = np.tril(m, -1).sum()
    p_draw = np.trace(m)
    p_away = np.triu(m, 1).sum()
    return float(p_home), float(p_draw), float(p_away)


def train_goal_models(df: pd.DataFrame | None = None) -> dict:
    df = build() if df is None else df
    # Poisson needs counts as targets; drop missing.
    df = df.dropna(subset=["home_score", "away_score"]).copy()
    # Time split
    train = df[df["date"] <= pd.Timestamp("2021-12-31")]
    valid = df[(df["date"] > pd.Timestamp("2021-12-31")) & (df["date"] <= pd.Timestamp("2024-12-31"))]

    X_tr = train[FEATURE_COLUMNS].astype(float).to_numpy()
    X_va = valid[FEATURE_COLUMNS].astype(float).to_numpy()
    w_tr = train["tournament_weight"].to_numpy()

    common = dict(
        n_estimators=600,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.85,
        reg_lambda=1.0,
        objective="count:poisson",
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
    )
    home_reg = xgb.XGBRegressor(**common)
    home_reg.fit(
        X_tr, train["home_score"].to_numpy(),
        sample_weight=w_tr,
        eval_set=[(X_va, valid["home_score"].to_numpy())], verbose=False,
    )
    away_reg = xgb.XGBRegressor(**common)
    away_reg.fit(
        X_tr, train["away_score"].to_numpy(),
        sample_weight=w_tr,
        eval_set=[(X_va, valid["away_score"].to_numpy())], verbose=False,
    )
    # Quick validation readout
    lh_va = home_reg.predict(X_va)
    la_va = away_reg.predict(X_va)
    mae_h = float(np.mean(np.abs(lh_va - valid["home_score"].to_numpy())))
    mae_a = float(np.mean(np.abs(la_va - valid["away_score"].to_numpy())))
    print(f"[goals] validation MAE  home={mae_h:.3f}  away={mae_a:.3f}")

    artefact = {
        "feature_columns": FEATURE_COLUMNS,
        "home_reg": home_reg,
        "away_reg": away_reg,
        "rho": RHO,
        "mae": {"home": mae_h, "away": mae_a},
    }
    path = MODELS_DIR / "goals_model.pkl"
    with open(path, "wb") as f:
        pickle.dump(artefact, f)
    print(f"[goals] wrote {path}")
    return artefact


def load_goals_model() -> dict:
    with open(MODELS_DIR / "goals_model.pkl", "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    train_goal_models()
