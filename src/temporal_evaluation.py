"""
Temporal (out-of-time) validation — fit on year t, test on year t+1.

This addresses Reviewer 1's request to check model stability under
epidemiological and policy drift. The manuscript reports a 2015→2016
evaluation using two PUF releases.

The function is deliberately simple: load, merge, strip leakage, preprocess
with a single preprocessor fitted on the earlier year, and score each of the
pre-selected top models on the later year. No CV here — a single train/test
pair is the whole point of a temporal validation.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List

import numpy as np

from .evaluation import all_metrics
from .models_ann import build_ann, fit_ann
from .preprocessing import FoldPreprocessor, feature_matrix, load_and_merge, strip_leakage_and_ids


def temporal_evaluate_sklearn(
    train_year_paths: Dict[str, str],
    test_year_paths: Dict[str, str],
    targets: Dict[str, str],
    model_factory: Callable,
    target: str,
) -> Dict[str, float]:
    """
    Fit a single sklearn-style model on the earlier year, score on the later.
    """
    df_train = strip_leakage_and_ids(load_and_merge(**train_year_paths))
    df_test  = strip_leakage_and_ids(load_and_merge(**test_year_paths))

    # Align columns — the two years may differ slightly in schema; keep the
    # intersection of numeric columns.
    common = sorted(set(df_train.columns) & set(df_test.columns))
    df_train = df_train[common]
    df_test  = df_test[common]

    target_col = targets[target]
    y_tr = df_train[target_col].values
    y_te = df_test[target_col].values
    X_tr = feature_matrix(df_train, drop_targets=tuple(targets.values())).values
    X_te = feature_matrix(df_test,  drop_targets=tuple(targets.values())).values

    pre = FoldPreprocessor()
    X_tr_s = pre.fit_transform_X(X_tr)
    X_te_s = pre.transform_X(X_te)
    y_tr_t = pre.transform_y(y_tr, target)

    model = model_factory().fit(X_tr_s, y_tr_t)
    y_pred = pre.invert_y(model.predict(X_te_s), target)
    return all_metrics(y_te, y_pred)


def temporal_evaluate_ann(
    train_year_paths: Dict[str, str],
    test_year_paths: Dict[str, str],
    targets: Dict[str, str],
    hp: Dict[str, Any],
    target: str,
    epochs: int = 120,
    patience: int = 10,
) -> Dict[str, float]:
    """
    Same idea but for a Keras ANN with a fixed hyperparameter dict —
    typically the best HP previously found by GWO or WOA.
    """
    df_train = strip_leakage_and_ids(load_and_merge(**train_year_paths))
    df_test  = strip_leakage_and_ids(load_and_merge(**test_year_paths))
    common = sorted(set(df_train.columns) & set(df_test.columns))
    df_train, df_test = df_train[common], df_test[common]

    target_col = targets[target]
    y_tr = df_train[target_col].values
    y_te = df_test[target_col].values
    X_tr = feature_matrix(df_train, drop_targets=tuple(targets.values())).values
    X_te = feature_matrix(df_test,  drop_targets=tuple(targets.values())).values

    pre = FoldPreprocessor()
    X_tr_s = pre.fit_transform_X(X_tr)
    X_te_s = pre.transform_X(X_te)
    y_tr_t = pre.transform_y(y_tr, target)

    model = build_ann(hp, X_tr_s.shape[1])
    fit_ann(model, X_tr_s, y_tr_t, epochs=epochs, patience=patience)
    y_pred = pre.invert_y(model.predict(X_te_s, verbose=0).ravel(), target)
    return all_metrics(y_te, y_pred)
