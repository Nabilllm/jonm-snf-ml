"""
SHAP (SHapley Additive exPlanations) wrappers for the two best ANNs.

Three outputs per target (both saved to results/figures/):

    * Global mean |SHAP| ranking table of the top 10 features.
    * SHAP beeswarm summary plot (Figures 8 and 9 in the manuscript).
    * A facility-level SHAP waterfall for an illustrative single row
      (Figure 10 in the manuscript).

The DeepExplainer is used because both target models are Keras-based ANNs.
Background samples are drawn without replacement from the training set
(size configurable via ``configs/default.yaml``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def compute_shap_values(model, X_train: np.ndarray, X_explain: np.ndarray,
                        background_samples: int = 200, seed: int = 42):
    """
    Compute SHAP values for a Keras model.

    Lazy-imported so a user who only wants the main CV results doesn't need
    SHAP installed.
    """
    import shap

    rng = np.random.default_rng(seed)
    bg_idx = rng.choice(len(X_train), size=min(background_samples, len(X_train)), replace=False)
    background = X_train[bg_idx]

    explainer = shap.DeepExplainer(model, background)
    sv = explainer.shap_values(X_explain)

    # DeepExplainer returns either an array or a length-1 list depending on
    # the network's output shape. Normalise to a 2-D array.
    if isinstance(sv, list):
        sv = sv[0]
    if sv.ndim == 3:
        sv = sv[:, :, 0]
    return sv


def global_ranking(shap_vals: np.ndarray, feature_names: List[str], top_k: int = 10) -> pd.DataFrame:
    """Rank features by mean |SHAP|, descending."""
    mean_abs = np.abs(shap_vals).mean(axis=0)
    df = pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
    return df.sort_values("mean_abs_shap", ascending=False).head(top_k).reset_index(drop=True)


def plot_beeswarm(shap_vals: np.ndarray, X_explain: np.ndarray,
                  feature_names: List[str], out_path: Path, title: str,
                  max_display: int = 10) -> None:
    """Save a SHAP beeswarm summary plot."""
    import shap

    plt.figure()
    shap.summary_plot(shap_vals, X_explain, feature_names=feature_names,
                      max_display=max_display, show=False)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_waterfall(shap_vals_row: np.ndarray, expected_value: float,
                   feature_values: np.ndarray, feature_names: List[str],
                   out_path: Path, title: str) -> None:
    """Save a per-facility SHAP waterfall plot."""
    import shap

    explanation = shap.Explanation(
        values=shap_vals_row,
        base_values=expected_value,
        data=feature_values,
        feature_names=feature_names,
    )
    plt.figure()
    shap.plots.waterfall(explanation, show=False)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
