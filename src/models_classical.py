"""
Ten classical regressors, each wrapped behind a zero-argument factory.

Factories (rather than pre-built instances) are important because every CV
fold needs a *fresh* model — some sklearn estimators (Random Forest, Gradient
Boosting) carry state across fits in subtle ways, and tests get flaky if we
accidentally reuse one. Returning a callable also makes it easy to parametrise
the list from a config file.
"""

from __future__ import annotations

from typing import Callable, Dict

from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    AdaBoostRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)


def classical_model_factories(seed: int = 42) -> Dict[str, Callable]:
    """
    Return a dict mapping model names to zero-argument factories.

    Hyperparameters are intentionally kept at sensible library defaults so
    this panel represents a fair "out of the box" baseline against which the
    metaheuristic-tuned ANNs are compared. The only exceptions are the two
    forest ensembles, where we raise ``n_estimators`` from 100 (sklearn 1.4
    default) to 200 because 200 trees is widely reported as the point of
    diminishing returns for tabular regression on this scale of sample.
    """
    return {
        # --- Regularised linear baselines ---
        "Linear Regression": lambda: LinearRegression(),
        "Ridge":             lambda: Ridge(),
        "Lasso":             lambda: Lasso(max_iter=5000),
        "ElasticNet":        lambda: ElasticNet(max_iter=5000),

        # --- Single learners (local vs partition-based) ---
        "KNN":               lambda: KNeighborsRegressor(),
        "Decision Tree":     lambda: DecisionTreeRegressor(random_state=seed),

        # --- Tree ensembles (the strong classical competitors) ---
        "Random Forest":     lambda: RandomForestRegressor(
            n_estimators=200, random_state=seed, n_jobs=-1),
        "Extra Trees":       lambda: ExtraTreesRegressor(
            n_estimators=200, random_state=seed, n_jobs=-1),
        "Gradient Boosting": lambda: GradientBoostingRegressor(random_state=seed),
        "AdaBoost":          lambda: AdaBoostRegressor(random_state=seed),
    }
