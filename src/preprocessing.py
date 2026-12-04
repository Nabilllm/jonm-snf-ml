"""
Data loading, leakage audit, missing-data handling, encoding, and target transformation.

The whole preprocessing pipeline is fold-aware: imputation, scaling, and target
transformation are fitted on each training fold only, so nothing from the
held-out fold can leak into the preprocessor's parameters. That's why we return
``fit_fold_preprocessor`` factories rather than pre-fitted objects.

The leakage audit (``audit_leakage``) is run once, up-front, and reports any
candidate feature whose correlation with either target exceeds a conservative
threshold (0.95 by default). We removed three variables on inspection:

    * Total SNF Charge Amount
    * Total Medicare Allowed Amount
    * Total Medicare Standardised Payment Amount

All three are deterministic transformations of the cost target under the CMS
payment formula and so would cause severe target leakage if left in the matrix.

Two per-day economic variables (Average Charge per Day, Average Payment per Day)
pass the audit — they reflect case-mix intensity rather than target derivation —
and are retained in the primary analysis. A sensitivity analysis in
``src/sensitivity.py`` removes them anyway, to show that the headline results
do not depend on their inclusion.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, StandardScaler


# ---------------------------------------------------------------------------
# Columns that are either identifiers (not predictive) or carry direct cost
# leakage (would deterministically encode the target). Listed here once so
# they are visible to every reviewer who opens the file.
# ---------------------------------------------------------------------------

IDENTIFIER_COLS: List[str] = [
    "Provider ID",
    "Facility Name",
    "Street Address",
    "ZIP Code",
    "City",
    "State",            # retained as a feature only *after* label encoding; see below
]

DIRECT_LEAKAGE_COLS: List[str] = [
    "Total SNF Charge Amount",
    "Total SNF Medicare Allowed Amount",
    "Total SNF Medicare Standard Payment Amount",
]


# ===========================================================================
# 1.  Load + merge the two PUF tables
# ===========================================================================

def load_and_merge(provider_path: str, rug_path: str) -> pd.DataFrame:
    """
    Load the Provider Aggregate and Provider-by-RUG tables and merge them on
    Provider ID with a left join (provider-side driven).

    Parameters
    ----------
    provider_path : str
        Path to the Provider Aggregate Report CSV (one row per SNF).
    rug_path : str
        Path to the Provider-by-RUG summary CSV (one row per SNF after
        ``build_rug_summary`` has collapsed the raw per-RUG rows).

    Returns
    -------
    pandas.DataFrame
        Merged matrix. Expected shape for the 2016 release: (13 845, 37).
    """
    df1 = pd.read_csv(provider_path)
    df3 = pd.read_csv(rug_path)
    merged = df1.merge(df3, on="Provider ID", how="left")
    return merged


def build_rug_summary(raw_per_rug: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse the raw Provider-by-RUG table (multiple rows per provider, one
    per RUG) into one row per provider.

    This is only needed if you are starting from the raw CMS release rather
    than the already-summarised CSV. The function is kept here so a reviewer
    can see exactly how the second table was constructed.

    Returns a dataframe with these five columns:

        Provider ID, Number of RUG categories used,
        Average SNF Charge Amount Per Day,
        Average SNF Medicare Payment Amount Per Day,
        Mean Total Days
    """
    grouped = raw_per_rug.groupby("Provider ID", as_index=False).agg(
        **{
            "Number of RUG categories used": ("RUG", "nunique"),
            "Average SNF Charge Amount Per Day": ("Average SNF Charge Amount Per Day", "mean"),
            "Average SNF Medicare Payment Amount Per Day": (
                "Average SNF Medicare Payment Amount Per Day", "mean"),
            "Mean Total Days": ("Total Days", "mean"),
        }
    )
    return grouped


# ===========================================================================
# 2.  Leakage audit
# ===========================================================================

def audit_leakage(
    df: pd.DataFrame,
    targets: Dict[str, str],
    threshold: float = 0.95,
) -> pd.DataFrame:
    """
    For every candidate numeric feature, compute Pearson correlation against
    each target. Any feature whose |r| exceeds ``threshold`` for either
    target is flagged as a leakage candidate.

    Returns a dataframe with columns:
        feature, pearson_cost, pearson_los, flag
    """
    rows = []
    for col in df.columns:
        if col in IDENTIFIER_COLS or col in targets.values():
            continue
        vals = pd.to_numeric(df[col], errors="coerce")
        if vals.notna().sum() < 100:
            continue  # too sparse to compute a stable correlation

        corrs = {}
        for key, tcol in targets.items():
            if tcol in df.columns:
                mask = vals.notna() & df[tcol].notna()
                corrs[key] = float(vals[mask].corr(df[tcol][mask]))
            else:
                corrs[key] = np.nan

        rows.append({
            "feature": col,
            "pearson_cost": corrs.get("cost", np.nan),
            "pearson_los":  corrs.get("los",  np.nan),
            "flag": "LEAK?" if any(abs(c) > threshold for c in corrs.values() if pd.notna(c)) else "OK",
        })
    return pd.DataFrame(rows).sort_values("pearson_cost", ascending=False).reset_index(drop=True)


# ===========================================================================
# 3.  Drop identifiers + direct-leakage columns, label-encode State
# ===========================================================================

def strip_leakage_and_ids(df: pd.DataFrame, extra_cols: List[str] | None = None) -> pd.DataFrame:
    """
    Remove identifiers and direct-leakage columns. Label-encode State so it
    survives as an integer feature.

    ``extra_cols`` is used by the leakage-sensitivity analysis to also drop
    the two per-day economic variables; leave it as None for the primary run.
    """
    df = df.copy()
    to_drop = list(DIRECT_LEAKAGE_COLS)
    if extra_cols:
        to_drop.extend(extra_cols)
    df = df.drop(columns=[c for c in to_drop if c in df.columns], errors="ignore")

    # State → integer; LabelEncoder handles unseen values at predict time by
    # raising, which is what we want (state can't suddenly appear out of
    # sample on a national dataset).
    if "State" in df.columns:
        df["State"] = LabelEncoder().fit_transform(df["State"].astype(str))

    # Drop the remaining pure identifiers.
    df = df.drop(columns=[c for c in IDENTIFIER_COLS if c != "State" and c in df.columns],
                 errors="ignore")
    return df


# ===========================================================================
# 4.  Fold-aware preprocessor
# ===========================================================================

class FoldPreprocessor:
    """
    Impute → variance-filter → standardise, fitted on a single training fold.

    All three components fit on the training fold and transform both the
    training and held-out fold. The target log1p transform is also applied
    here so that the complete fold-local pipeline is auditable in one place.
    """

    def __init__(self, variance_threshold: float = 0.01, log_transform_cost: bool = True):
        self.variance_threshold = variance_threshold
        self.log_transform_cost = log_transform_cost
        self.imputer: SimpleImputer | None = None
        self.vt: VarianceThreshold | None = None
        self.scaler: StandardScaler | None = None

    # ---- X side ----------------------------------------------------------

    def fit_transform_X(self, X_train: np.ndarray) -> np.ndarray:
        self.imputer = SimpleImputer(strategy="median").fit(X_train)
        X_train = self.imputer.transform(X_train)
        self.vt = VarianceThreshold(threshold=self.variance_threshold).fit(X_train)
        X_train = self.vt.transform(X_train)
        self.scaler = StandardScaler().fit(X_train)
        return self.scaler.transform(X_train)

    def transform_X(self, X_test: np.ndarray) -> np.ndarray:
        X_test = self.imputer.transform(X_test)
        X_test = self.vt.transform(X_test)
        return self.scaler.transform(X_test)

    # ---- y side ----------------------------------------------------------

    def transform_y(self, y: np.ndarray, target_name: str) -> np.ndarray:
        """Apply log1p only to the cost target; LOS is left on its native scale."""
        if target_name == "cost" and self.log_transform_cost:
            return np.log1p(y)
        return y

    def invert_y(self, y_pred: np.ndarray, target_name: str) -> np.ndarray:
        """Undo log1p for the cost target so metrics report in dollars."""
        if target_name == "cost" and self.log_transform_cost:
            return np.expm1(y_pred)
        return y_pred


# ===========================================================================
# 5.  Diagnostics
# ===========================================================================

def report_missingness(df: pd.DataFrame) -> pd.DataFrame:
    """One-row-per-variable missingness profile."""
    miss = (df.isna().mean() * 100).round(2).to_frame("missing_%")
    miss["dtype"] = df.dtypes.astype(str).values
    return miss.sort_values("missing_%", ascending=False)


def report_target_skewness(df: pd.DataFrame, targets: Dict[str, str]) -> pd.DataFrame:
    """Skewness of the two targets (raw and log1p for cost)."""
    out = []
    for key, col in targets.items():
        vals = df[col].dropna().values
        row = {"target": key, "column": col, "raw_skew": float(skew(vals))}
        if key == "cost":
            row["log1p_skew"] = float(skew(np.log1p(vals[vals > 0])))
        out.append(row)
    return pd.DataFrame(out)


def feature_matrix(df: pd.DataFrame, drop_targets: Tuple[str, ...]) -> pd.DataFrame:
    """Return the numeric feature matrix (targets removed)."""
    cols = [c for c in df.columns if c not in drop_targets]
    return df[cols].select_dtypes(include=[np.number]).copy()
