"""Elo-only logistic regression baseline.

Maps (home_elo - away_elo + home_advantage) to (P(H), P(D), P(A))
using a multinomial logistic regression fit on the training data.
Serves as a sanity benchmark for the gradient boosting models.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


class EloBaseline:
    def __init__(self) -> None:
        self.clf = LogisticRegression(max_iter=1000)

    def fit(self, df: pd.DataFrame) -> "EloBaseline":
        X = df[["diff_elo_pre", "neutral"]].to_numpy()
        y = df["label"].to_numpy()
        self.clf.fit(X, y)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = df[["diff_elo_pre", "neutral"]].to_numpy()
        return self.clf.predict_proba(X)
