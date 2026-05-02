"""XGBoost + LightGBM multiclass outcome models (Home / Draw / Away).

Uses time-based train/validation split and isotonic calibration on the
validation fold. The winner (lowest validation log-loss) is chosen as
the production model; optionally both are blended.
"""
from __future__ import annotations

import pickle
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from src.config import DATA_PROC, MODELS_DIR
from src.features.build import FEATURE_COLUMNS, build
from src.models.baseline import EloBaseline
from src.models.evaluate import summarise

try:
    import xgboost as xgb
except ImportError as e:  # pragma: no cover
    raise SystemExit("xgboost not installed — run pip install -r requirements.txt") from e
try:
    import lightgbm as lgb
except ImportError as e:  # pragma: no cover
    raise SystemExit("lightgbm not installed — run pip install -r requirements.txt") from e

TRAIN_END = pd.Timestamp("2021-12-31")
VALID_END = pd.Timestamp("2024-12-31")


@dataclass
class CalibratedMulticlass:
    """Per-class isotonic calibration wrapper."""
    calibrators: list[IsotonicRegression]

    def apply(self, probs: np.ndarray) -> np.ndarray:
        cal = np.stack(
            [self.calibrators[i].predict(probs[:, i].clip(1e-6, 1 - 1e-6)) for i in range(probs.shape[1])],
            axis=1,
        )
        cal = cal.clip(1e-6, 1 - 1e-6)
        cal /= cal.sum(axis=1, keepdims=True)
        return cal


def _fit_calibration(val_probs: np.ndarray, y_val: np.ndarray, n_classes: int = 3) -> CalibratedMulticlass:
    cals = []
    for i in range(n_classes):
        ir = IsotonicRegression(out_of_bounds="clip")
        target = (y_val == i).astype(float)
        ir.fit(val_probs[:, i], target)
        cals.append(ir)
    return CalibratedMulticlass(cals)


def _time_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = df[df["date"] <= TRAIN_END]
    valid = df[(df["date"] > TRAIN_END) & (df["date"] <= VALID_END)]
    test = df[df["date"] > VALID_END]
    return train, valid, test


def _prep_xy(df: pd.DataFrame):
    X = df[FEATURE_COLUMNS].astype(float).to_numpy()
    y = df["label"].to_numpy()
    w = df["tournament_weight"].to_numpy()
    return X, y, w


def train_models(df: pd.DataFrame | None = None) -> dict:
    df = build() if df is None else df
    train, valid, test = _time_split(df)
    print(f"[train] sizes  train={len(train):,}  valid={len(valid):,}  test={len(test):,}")

    X_tr, y_tr, w_tr = _prep_xy(train)
    X_va, y_va, _ = _prep_xy(valid)
    X_te, y_te, _ = _prep_xy(test)

    # --- Baseline ---
    base = EloBaseline().fit(train)
    p_base_va = base.predict_proba(valid)
    p_base_te = base.predict_proba(test)
    base_val = summarise("Elo baseline [valid]", y_va, p_base_va)
    base_test = summarise("Elo baseline [test]", y_te, p_base_te) if len(test) else None

    # --- XGBoost ---
    xgb_clf = xgb.XGBClassifier(
        n_estimators=800,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.85,
        reg_lambda=1.0,
        objective="multi:softprob",
        num_class=3,
        tree_method="hist",
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
    )
    xgb_clf.fit(
        X_tr, y_tr, sample_weight=w_tr,
        eval_set=[(X_va, y_va)], verbose=False,
    )
    p_xgb_va = xgb_clf.predict_proba(X_va)
    p_xgb_te = xgb_clf.predict_proba(X_te) if len(test) else None
    xgb_val = summarise("XGBoost [valid, raw]", y_va, p_xgb_va)

    xgb_cal = _fit_calibration(p_xgb_va, y_va)
    p_xgb_va_c = xgb_cal.apply(p_xgb_va)
    summarise("XGBoost [valid, calibrated]", y_va, p_xgb_va_c)
    xgb_test = None
    if p_xgb_te is not None:
        p_xgb_te_c = xgb_cal.apply(p_xgb_te)
        xgb_test = summarise("XGBoost [test, calibrated]", y_te, p_xgb_te_c)

    # --- LightGBM ---
    lgb_clf = lgb.LGBMClassifier(
        n_estimators=1200,
        max_depth=-1,
        num_leaves=63,
        learning_rate=0.04,
        subsample=0.9,
        colsample_bytree=0.85,
        reg_lambda=1.0,
        objective="multiclass",
        num_class=3,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgb_clf.fit(
        X_tr, y_tr, sample_weight=w_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    p_lgb_va = lgb_clf.predict_proba(X_va)
    p_lgb_te = lgb_clf.predict_proba(X_te) if len(test) else None
    lgb_val = summarise("LightGBM [valid, raw]", y_va, p_lgb_va)

    lgb_cal = _fit_calibration(p_lgb_va, y_va)
    p_lgb_va_c = lgb_cal.apply(p_lgb_va)
    summarise("LightGBM [valid, calibrated]", y_va, p_lgb_va_c)
    lgb_test = None
    if p_lgb_te is not None:
        p_lgb_te_c = lgb_cal.apply(p_lgb_te)
        lgb_test = summarise("LightGBM [test, calibrated]", y_te, p_lgb_te_c)

    # --- Blend (simple average of calibrated probabilities) ---
    blend_va = 0.5 * p_xgb_va_c + 0.5 * p_lgb_va_c
    blend_val = summarise("Blend [valid]", y_va, blend_va)
    blend_test = None
    if len(test):
        blend_te = 0.5 * xgb_cal.apply(p_xgb_te) + 0.5 * lgb_cal.apply(p_lgb_te)
        blend_test = summarise("Blend [test]", y_te, blend_te)

    # Pick the best by validation log-loss
    contenders = {
        "xgb": (xgb_val["log_loss"], xgb_clf, xgb_cal),
        "lgb": (lgb_val["log_loss"], lgb_clf, lgb_cal),
    }
    best_name = min(contenders, key=lambda k: contenders[k][0])
    print(f"[train] best single model: {best_name}")

    artefact = {
        "feature_columns": FEATURE_COLUMNS,
        "xgb": xgb_clf,
        "xgb_calibrator": xgb_cal,
        "lgb": lgb_clf,
        "lgb_calibrator": lgb_cal,
        "best": best_name,
        "metrics": {
            "valid": {"baseline": base_val, "xgb": xgb_val, "lgb": lgb_val, "blend": blend_val},
            "test": {"baseline": base_test, "xgb": xgb_test, "lgb": lgb_test, "blend": blend_test},
        },
    }
    path = MODELS_DIR / "outcome_model.pkl"
    with open(path, "wb") as f:
        pickle.dump(artefact, f)
    print(f"[train] wrote {path}")
    return artefact


def predict_outcome(artefact: dict, X: np.ndarray) -> np.ndarray:
    """Return calibrated blend probabilities P(H, D, A) for feature matrix X."""
    p_x = artefact["xgb"].predict_proba(X)
    p_l = artefact["lgb"].predict_proba(X)
    p_xc = artefact["xgb_calibrator"].apply(p_x)
    p_lc = artefact["lgb_calibrator"].apply(p_l)
    blend = 0.5 * p_xc + 0.5 * p_lc
    blend = blend.clip(1e-6, 1 - 1e-6)
    blend /= blend.sum(axis=1, keepdims=True)
    return blend


def load_outcome_model() -> dict:
    path = MODELS_DIR / "outcome_model.pkl"
    with open(path, "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    try:
        train_models()
    except Exception as exc:
        print(f"[outcome] FAILED: {exc}", file=sys.stderr)
        raise
