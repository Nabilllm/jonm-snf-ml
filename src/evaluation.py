"""
Metric computation and paired significance tests.

We report six primary metrics plus two outlier-robust metrics:

    Primary (reported in Tables 4 and 5):
        RMSE, MAE, MedAE, MAPE, R², Explained Variance

    Robust (added in Revision 1 per Reviewer 2 point R2.7):
        Spearman rank correlation
        Huber loss (delta = 1.35 × MAD)

All metrics are computed on the back-transformed target scale so the numbers
report in dollars (cost) or days (LOS). Transformation itself is handled by
``FoldPreprocessor`` in ``preprocessing.py``.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, ttest_rel
from sklearn.metrics import (
    explained_variance_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)


def huber_loss(y_true: np.ndarray, y_pred: np.ndarray, delta: float | None = None) -> float:
    """
    Huber loss — quadratic for small residuals, linear for large ones.

    When ``delta`` is None we use 1.35 × MAD, which is the common robust
    default and avoids having to hand-pick a scale for every target.
    """
    r = y_true - y_pred
    if delta is None:
        mad = float(np.median(np.abs(r - np.median(r)))) or 1.0
        delta = 1.35 * mad
    abs_r = np.abs(r)
    quad = np.minimum(abs_r, delta)
    lin = abs_r - quad
    return float(np.mean(0.5 * quad ** 2 + delta * lin))


def all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute the eight metrics in one call. Returns a flat dict."""
    return {
        "RMSE":     float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE":      float(mean_absolute_error(y_true, y_pred)),
        "MedAE":    float(median_absolute_error(y_true, y_pred)),
        "MAPE":     float(mean_absolute_percentage_error(y_true, y_pred)),
        "R2":       float(r2_score(y_true, y_pred)),
        "EV":       float(explained_variance_score(y_true, y_pred)),
        "Spearman": float(spearmanr(y_true, y_pred).correlation),
        "Huber":    huber_loss(y_true, y_pred),
    }


def summarise_folds(fold_metrics: List[Dict[str, float]]) -> pd.DataFrame:
    """Turn a list of per-fold metric dicts into one mean ± SD summary row."""
    df = pd.DataFrame(fold_metrics)
    summary = {}
    for metric in df.columns:
        mean, sd = df[metric].mean(), df[metric].std()
        summary[metric] = f"{mean:.4f} ± {sd:.4f}"
    return pd.DataFrame([summary])


def paired_improvement(
    baseline: List[Dict[str, float]],
    candidate: List[Dict[str, float]],
    metric: str = "R2",
) -> Dict[str, float]:
    """
    Paired two-sided t-test between baseline and candidate on per-fold metric.

    Used for the improvement quantification in Section 5.2 of the manuscript
    (Reviewer 2 point R2.10). Both inputs must be lists of per-fold dicts of
    equal length — enforced by using the same CV splitter for all models.
    """
    bl = np.array([m[metric] for m in baseline])
    cn = np.array([m[metric] for m in candidate])
    diff = cn - bl
    t_stat, p_val = ttest_rel(cn, bl)

    return {
        "mean_baseline":   float(bl.mean()),
        "mean_candidate":  float(cn.mean()),
        "mean_difference": float(diff.mean()),
        "relative_pct":    float(diff.mean() / abs(bl.mean()) * 100.0),
        "t_statistic":     float(t_stat),
        "p_value":         float(p_val),
    }
