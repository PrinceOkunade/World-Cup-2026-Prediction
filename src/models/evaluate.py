"""Model evaluation helpers: log-loss, Brier, accuracy, calibration."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss


def multiclass_brier(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Mean squared error across classes (Brier score for multiclass)."""
    n_classes = y_prob.shape[1]
    onehot = np.eye(n_classes)[y_true]
    return float(np.mean(np.sum((y_prob - onehot) ** 2, axis=1)))


def summarise(name: str, y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    labels = list(range(y_prob.shape[1]))
    ll = log_loss(y_true, y_prob, labels=labels)
    brier = multiclass_brier(y_true, y_prob)
    acc = accuracy_score(y_true, np.argmax(y_prob, axis=1))
    print(f"{name:30s} log_loss={ll:.4f}  brier={brier:.4f}  acc={acc:.4f}")
    return {"model": name, "log_loss": ll, "brier": brier, "accuracy": acc}
