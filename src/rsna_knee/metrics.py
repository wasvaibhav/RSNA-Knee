"""Competition metric: macro-averaged ROC AUC over the 12 labels."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def per_label_auc(y_true: np.ndarray, y_pred: np.ndarray) -> list[float]:
    """AUC per column; NaN where a column has one class only or no labels."""
    out = []
    for j in range(y_true.shape[1]):
        t, p = y_true[:, j], y_pred[:, j]
        ok = ~np.isnan(t)
        t = t[ok].round()  # soft targets from reports are binarised for scoring
        if len(np.unique(t)) < 2:
            out.append(float("nan"))
        else:
            out.append(float(roc_auc_score(t, p[ok])))
    return out


def macro_auc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    aucs = per_label_auc(y_true, y_pred)
    return float(np.nanmean(aucs)) if not np.all(np.isnan(aucs)) else float("nan")
