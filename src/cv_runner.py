"""
The 5-fold stratified cross-validation runner, plus a nested-CV wrapper for
the metaheuristic-tuned ANNs.

Everything that uses CV in the manuscript routes through here. Having a single
runner for all 17 models is what guarantees the apples-to-apples comparison
the reviewers asked for (R2.3, R2.4).

High-level flow:

    for each outer fold:
        1. Split (stratified on target quantile).
        2. Fit a FoldPreprocessor on the training fold only.
        3. Transform X and y for both train and test using that preprocessor.
        4. Train the model (or run metaheuristic + retrain for GWO/WOA).
        5. Predict, inverse-transform back to the original scale.
        6. Compute metrics on the original-scale predictions.

    return DataFrame of per-fold metric dicts.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .evaluation import all_metrics
from .models_ann import baseline_ann_hp, build_ann, fit_ann
from .optimisers import decode, gwo, make_ann_fitness, woa
from .preprocessing import FoldPreprocessor


# ===========================================================================
# Helpers
# ===========================================================================

def _stratify(y: np.ndarray, target: str, quantiles_cost: int = 5, quantiles_los: int = 4) -> np.ndarray:
    """Build the integer bucket used by StratifiedKFold."""
    q = quantiles_cost if target == "cost" else quantiles_los
    return pd.qcut(y, q=q, labels=False, duplicates="drop").astype(int)


# ===========================================================================
# Classical / default-ANN CV runner
# ===========================================================================

def run_cv_sklearn(
    X: pd.DataFrame,
    y: np.ndarray,
    model_factory: Callable,
    target: str,
    cv_cfg: Dict[str, Any],
    seed: int = 42,
) -> List[Dict[str, float]]:
    """
    5-fold stratified CV for any sklearn-style model.

    Returns a list of per-fold metric dicts (one dict per outer fold).
    """
    k = cv_cfg["outer_folds"]
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    buckets = _stratify(y, target, cv_cfg["strata_quantiles_cost"], cv_cfg["strata_quantiles_los"])

    fold_metrics = []
    for fi, (tr, te) in enumerate(skf.split(X, buckets)):
        X_tr, X_te = X.iloc[tr].values, X.iloc[te].values
        y_tr, y_te = y[tr], y[te]

        pre = FoldPreprocessor()
        X_tr_s = pre.fit_transform_X(X_tr)
        X_te_s = pre.transform_X(X_te)
        y_tr_t = pre.transform_y(y_tr, target)

        model = model_factory().fit(X_tr_s, y_tr_t)
        y_pred_t = model.predict(X_te_s)
        y_pred = pre.invert_y(y_pred_t, target)

        fold_metrics.append(all_metrics(y_te, y_pred))

    return fold_metrics


# ===========================================================================
# Default ANN runner (Keras)
# ===========================================================================

def run_cv_default_ann(
    X: pd.DataFrame,
    y: np.ndarray,
    hp: Dict[str, Any],
    target: str,
    cv_cfg: Dict[str, Any],
    seed: int = 42,
    epochs: int = 120,
    patience: int = 10,
    batch_size: int = 128,
) -> List[Dict[str, float]]:
    """5-fold stratified CV for a Keras ANN with fixed hyperparameters."""
    import tensorflow as tf

    k = cv_cfg["outer_folds"]
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    buckets = _stratify(y, target, cv_cfg["strata_quantiles_cost"], cv_cfg["strata_quantiles_los"])

    fold_metrics = []
    for fi, (tr, te) in enumerate(skf.split(X, buckets)):
        tf.keras.backend.clear_session()

        X_tr, X_te = X.iloc[tr].values, X.iloc[te].values
        y_tr, y_te = y[tr], y[te]

        pre = FoldPreprocessor()
        X_tr_s = pre.fit_transform_X(X_tr)
        X_te_s = pre.transform_X(X_te)
        y_tr_t = pre.transform_y(y_tr, target)

        model = build_ann(hp, X_tr_s.shape[1])
        fit_ann(model, X_tr_s, y_tr_t,
                epochs=epochs, patience=patience, batch_size=batch_size)

        y_pred_t = model.predict(X_te_s, verbose=0).ravel()
        y_pred = pre.invert_y(y_pred_t, target)
        fold_metrics.append(all_metrics(y_te, y_pred))

    return fold_metrics


# ===========================================================================
# Nested CV for metaheuristic-tuned ANNs (GWO, WOA)
# ===========================================================================

def run_nested_cv_metaheuristic(
    X: pd.DataFrame,
    y: np.ndarray,
    target: str,
    algorithm: str,                        # "gwo" or "woa"
    cv_cfg: Dict[str, Any],
    meta_cfg: Dict[str, Any],
    restart_seeds: List[int],
    seed: int = 42,
) -> Tuple[List[Dict[str, float]], List[Dict[str, Any]]]:
    """
    Outer 5-fold stratified CV; inner 3-fold CV inside the fitness function.

    For each outer fold:
        1. Preprocess.
        2. Run ``algorithm`` three times with different restart seeds,
           keep the best run (lowest inner-fold RMSE).
        3. Retrain a fresh ANN on the entire outer training fold with the
           winning hyperparameters.
        4. Score on the outer held-out fold.

    Returns
    -------
    (fold_metrics, best_hps_per_fold)
    """
    import tensorflow as tf

    search = {"gwo": gwo, "woa": woa}[algorithm.lower()]

    k = cv_cfg["outer_folds"]
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    buckets = _stratify(y, target, cv_cfg["strata_quantiles_cost"], cv_cfg["strata_quantiles_los"])

    fold_metrics: List[Dict[str, float]] = []
    best_hps: List[Dict[str, Any]] = []

    for fi, (tr, te) in enumerate(skf.split(X, buckets)):
        tf.keras.backend.clear_session()
        print(f"  Outer fold {fi + 1}/{k}  (algorithm = {algorithm.upper()})")

        X_tr, X_te = X.iloc[tr].values, X.iloc[te].values
        y_tr, y_te = y[tr], y[te]

        pre = FoldPreprocessor()
        X_tr_s = pre.fit_transform_X(X_tr)
        X_te_s = pre.transform_X(X_te)
        y_tr_t = pre.transform_y(y_tr, target)
        inverse_fn = lambda yp: pre.invert_y(yp, target)

        # Build the fitness function for this outer fold.
        fitness_fn = make_ann_fitness(
            X_tr_s, y_tr_t,
            inverse_fn=inverse_fn,
            y_true_original=y_tr,
            k_inner=cv_cfg["inner_folds"],
            epochs=meta_cfg["inner_epochs"],
            patience=meta_cfg["inner_patience"],
            batch_size=meta_cfg["batch_size"],
        )

        # Independent restarts — keep the best.
        best_vec, best_fit = None, float("inf")
        for restart_seed in restart_seeds:
            vec, history = search(
                fitness_fn,
                n_agents=meta_cfg["n_agents"],
                n_iters=meta_cfg["n_iters"],
                convergence_patience=meta_cfg["convergence_patience"],
                seed=restart_seed,
                verbose=False,
            )
            if history[-1] < best_fit:
                best_fit = history[-1]
                best_vec = vec

        best_hp = decode(best_vec)
        best_hps.append(best_hp)

        # Retrain a fresh ANN with the winning HP on the whole outer training fold.
        model = build_ann(best_hp, X_tr_s.shape[1])
        fit_ann(model, X_tr_s, y_tr_t,
                epochs=meta_cfg["final_epochs"],
                patience=meta_cfg["final_patience"],
                batch_size=meta_cfg["batch_size"])

        y_pred_t = model.predict(X_te_s, verbose=0).ravel()
        y_pred = pre.invert_y(y_pred_t, target)
        fold_metrics.append(all_metrics(y_te, y_pred))

    return fold_metrics, best_hps
