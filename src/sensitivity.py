"""
Three sensitivity analyses (Appendices A, B, C of the manuscript).

A — Leakage audit:
    Remove the two borderline per-day economic variables and re-run the
    top five models. Report ΔR² per model.

B — Winsorization:
    Winsorize cost at the 1st and 99th percentiles and re-run the best
    metaheuristic-tuned ANN. Report whether the model ranking is preserved.

C — Categorical encoding:
    Replace the 51-level label-encoded ``State`` with the 4-level
    ``Census Division`` (one-hot encoded) and re-run the top three models.

These functions are thin wrappers around the main CV runner — their job is
to prepare the modified feature matrix / target, then delegate.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.stats.mstats import winsorize

from .cv_runner import run_cv_sklearn
from .models_classical import classical_model_factories


# ---------------------------------------------------------------------------
# A — leakage sensitivity: drop the two per-day economic variables.
# ---------------------------------------------------------------------------

EXTRA_LEAKAGE_SENSITIVITY_COLS = [
    "Average SNF Charge Amount Per Day",
    "Average SNF Medicare Payment Amount Per Day",
]


def leakage_sensitivity(
    X: pd.DataFrame,
    y: np.ndarray,
    target: str,
    cv_cfg: Dict[str, Any],
    seed: int = 42,
) -> pd.DataFrame:
    """Remove per-day economic variables; re-run the top-five classical models."""
    X_slim = X.drop(columns=[c for c in EXTRA_LEAKAGE_SENSITIVITY_COLS if c in X.columns])
    picks = ["Extra Trees", "Random Forest", "Gradient Boosting", "Ridge", "Linear Regression"]
    factories = classical_model_factories(seed)

    rows = []
    for name in picks:
        if name not in factories:
            continue
        fold_m = run_cv_sklearn(X_slim, y, factories[name], target, cv_cfg, seed)
        r2_vals = [m["R2"] for m in fold_m]
        rows.append({"model": name, "mean_R2_slim": float(np.mean(r2_vals)),
                     "sd_R2_slim": float(np.std(r2_vals))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# B — winsorization sensitivity.
# ---------------------------------------------------------------------------

def winsorize_target(y: np.ndarray, lower_pct: float = 0.01, upper_pct: float = 0.01) -> np.ndarray:
    """Return a winsorized copy of the target (NumPy array, not masked)."""
    return np.array(winsorize(y, limits=[lower_pct, upper_pct]))


# ---------------------------------------------------------------------------
# C — categorical-encoding sensitivity: label-encoded State → one-hot Census Division.
# ---------------------------------------------------------------------------

# Rough mapping — refine before final run if you prefer the Census Bureau's
# official nine-region split. Four divisions keep the dimensionality low
# while still giving the model access to a geographic signal.
CENSUS_DIVISION_MAP = {
    # Northeast
    "CT": "NE", "ME": "NE", "MA": "NE", "NH": "NE", "RI": "NE", "VT": "NE",
    "NJ": "NE", "NY": "NE", "PA": "NE",
    # Midwest
    "IL": "MW", "IN": "MW", "MI": "MW", "OH": "MW", "WI": "MW",
    "IA": "MW", "KS": "MW", "MN": "MW", "MO": "MW", "NE": "MW",
    "ND": "MW", "SD": "MW",
    # South
    "DE": "S", "DC": "S", "FL": "S", "GA": "S", "MD": "S", "NC": "S",
    "SC": "S", "VA": "S", "WV": "S",
    "AL": "S", "KY": "S", "MS": "S", "TN": "S",
    "AR": "S", "LA": "S", "OK": "S", "TX": "S",
    # West
    "AZ": "W", "CO": "W", "ID": "W", "MT": "W", "NV": "W", "NM": "W",
    "UT": "W", "WY": "W",
    "AK": "W", "CA": "W", "HI": "W", "OR": "W", "WA": "W",
    # Territories collapsed into "S" as a pragmatic default.
    "PR": "S", "VI": "S", "GU": "S", "MP": "S", "AS": "S",
}


def remap_state_to_division(raw_merged: pd.DataFrame) -> pd.DataFrame:
    """
    Return a copy of the merged dataframe in which the original State
    column has been replaced by a 4-level Census Division one-hot encoding.
    """
    df = raw_merged.copy()
    df["Division"] = df["State"].astype(str).map(CENSUS_DIVISION_MAP).fillna("S")
    df = df.drop(columns=["State"])
    df = pd.get_dummies(df, columns=["Division"], drop_first=False)
    return df
