"""
Grey Wolf Optimiser (GWO) and Whale Optimisation Algorithm (WOA).

Both are implemented from the original specifications:

    * GWO — Mirjalili S, Mirjalili SM, Lewis A (2014).
      Grey wolf optimizer. Advances in Engineering Software 69: 46–61.
    * WOA — Mirjalili S, Lewis A (2016).
      The whale optimization algorithm. Advances in Engineering Software 95: 51–67.

The code is deliberately self-contained — no third-party metaheuristic
library — so that a reviewer can audit every line against the papers.

The two functions share a single ``fitness_fn`` contract: it takes a
continuous-valued search vector, decodes it into a hyperparameter dict,
scores a candidate ANN with inner 3-fold CV, and returns the mean inner-fold
RMSE on the back-transformed target scale. ``make_ann_fitness`` builds that
function for a given training fold and target.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Tuple

import numpy as np
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold

# ``build_ann`` is imported lazily inside ``make_ann_fitness`` so this module
# can be loaded (and the GWO/WOA algorithms tested on arbitrary fitness
# functions) without TensorFlow installed.


# ===========================================================================
# Search-space decoding
# ===========================================================================
#
# The search vector is 8-dimensional:
#
#   index 0   n_layers      1 .. 4         integer
#   index 1   units L1      8 .. 256       integer
#   index 2   units L2      8 .. 256       integer
#   index 3   units L3      8 .. 256       integer
#   index 4   units L4      8 .. 256       integer
#   index 5   dropout       0.0 .. 0.5     continuous
#   index 6   log10(lr)     -4.0 .. -2.0   continuous (so lr ∈ [1e-4, 1e-2])
#   index 7   opt_idx       0 .. 3         integer (Adam, RMSprop, SGD, Nadam)
#
# Integer slots are rounded at decode time, which lets GWO and WOA update
# positions in continuous space (where their update rules are defined) and
# only discretise at the moment we build a concrete network.

DEFAULT_LB = np.array([1,  8,   8,   8,   8,   0.0, -4.0, 0])
DEFAULT_UB = np.array([4,  256, 256, 256, 256, 0.5, -2.0, 3])


def decode(vec: np.ndarray) -> Dict[str, Any]:
    """Turn a continuous search vector into a ready-to-build HP dict."""
    vec = np.clip(vec, DEFAULT_LB, DEFAULT_UB)
    n_layers = int(round(vec[0]))
    units = [max(4, int(round(vec[1 + i]))) for i in range(n_layers)]
    dropout = float(vec[5])
    lr      = float(10 ** vec[6])
    opt_idx = int(np.clip(round(vec[7]), 0, 3))
    return dict(n_layers=n_layers, units=units, dropout=dropout, lr=lr, opt_idx=opt_idx)


# ===========================================================================
# Fitness function factory
# ===========================================================================

def make_ann_fitness(
    X_train: np.ndarray,
    y_train: np.ndarray,
    inverse_fn: Callable[[np.ndarray], np.ndarray],
    y_true_original: np.ndarray,
    k_inner: int = 3,
    epochs: int = 30,
    batch_size: int = 128,
    patience: int = 6,
    seed: int = 42,
) -> Callable[[np.ndarray], float]:
    """
    Build a fitness function for one outer training fold.

    Parameters
    ----------
    X_train, y_train
        The *preprocessed* and *target-transformed* training-fold data.
    inverse_fn
        Callable that undoes the target transform. For cost this is
        ``np.expm1``; for LOS it's the identity.
    y_true_original
        Training-fold targets in their *original* units, used to score
        candidates in interpretable units (dollars or days).
    k_inner, epochs, batch_size, patience
        Inner-CV settings. Kept deliberately modest because this function
        is called hundreds of times per outer fold.
    seed
        Seed for the inner KFold splitter. Fixed across candidates so that
        every candidate is scored on identical validation splits — this is
        the fairness guarantee the fitness function makes.

    Returns
    -------
    A function ``fitness(vec) -> float`` that returns the mean inner-fold
    RMSE on the back-transformed scale. Lower is better. On any training
    failure (NaN loss, overflow) it returns 1e12 so the optimiser moves on
    without crashing.
    """
    inner_kf = KFold(n_splits=k_inner, shuffle=True, random_state=seed)

    # Lazy TF imports — keeps unit tests of GWO/WOA on arbitrary fitness
    # functions runnable without TensorFlow.
    from .models_ann import build_ann
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping

    def fitness(vec: np.ndarray) -> float:
        hp = decode(vec)
        inner_rmse: List[float] = []
        try:
            for tr_idx, va_idx in inner_kf.split(X_train):
                X_tr, X_va = X_train[tr_idx], X_train[va_idx]
                y_tr, _    = y_train[tr_idx], y_train[va_idx]
                y_va_orig  = y_true_original[va_idx]

                tf.keras.backend.clear_session()
                model = build_ann(hp, X_tr.shape[1])
                es = EarlyStopping(monitor="val_loss", patience=patience,
                                   restore_best_weights=True)
                model.fit(X_tr, y_tr,
                          validation_split=0.15,
                          epochs=epochs, batch_size=batch_size,
                          callbacks=[es], verbose=0)
                y_pred = inverse_fn(model.predict(X_va, verbose=0).ravel())
                rmse = float(np.sqrt(mean_squared_error(y_va_orig, y_pred)))
                if not np.isfinite(rmse):
                    return 1e12
                inner_rmse.append(rmse)
            return float(np.mean(inner_rmse))
        except Exception:
            return 1e12

    return fitness


# ===========================================================================
# Grey Wolf Optimiser
# ===========================================================================

def gwo(fitness_fn: Callable[[np.ndarray], float],
        lb: np.ndarray = DEFAULT_LB,
        ub: np.ndarray = DEFAULT_UB,
        n_agents: int = 10,
        n_iters: int = 20,
        convergence_patience: int = 5,
        improve_threshold: float = 0.01,
        seed: int = 42,
        verbose: bool = True) -> Tuple[np.ndarray, List[float]]:
    """
    Standard continuous Grey Wolf Optimiser.

    The three best wolves at each iteration are the alpha, beta, and delta
    leaders; the rest of the pack updates its positions toward the mean of
    the three leaders. The coefficient ``a`` decreases linearly from 2 to 0
    across iterations so the search transitions from exploration to
    exploitation.

    Early stop: if the best fitness fails to improve by more than
    ``improve_threshold`` (default 1%) over ``convergence_patience``
    consecutive iterations, the search terminates.
    """
    rng = np.random.default_rng(seed)
    dim = len(lb)

    # Uniform random initialisation inside the bounds.
    pack = lb + rng.random((n_agents, dim)) * (ub - lb)
    fits = np.array([fitness_fn(w) for w in pack])

    order = np.argsort(fits)
    alpha, beta, delta = pack[order[0]].copy(), pack[order[1]].copy(), pack[order[2]].copy()
    best_fit = fits[order[0]]
    history: List[float] = [best_fit]
    no_improve = 0

    if verbose:
        print(f"[GWO] iter 0  best RMSE = {best_fit:.4f}")

    for t in range(1, n_iters + 1):
        a = 2 - 2 * t / n_iters

        for i in range(n_agents):
            # Element-wise update using the three leaders.
            r1, r2 = rng.random(dim), rng.random(dim)
            X1 = alpha - (2 * a * r1 - a) * np.abs((2 * r2) * alpha - pack[i])
            r1, r2 = rng.random(dim), rng.random(dim)
            X2 = beta  - (2 * a * r1 - a) * np.abs((2 * r2) * beta  - pack[i])
            r1, r2 = rng.random(dim), rng.random(dim)
            X3 = delta - (2 * a * r1 - a) * np.abs((2 * r2) * delta - pack[i])

            new_pos = np.clip((X1 + X2 + X3) / 3.0, lb, ub)
            new_fit = fitness_fn(new_pos)
            if new_fit < fits[i]:
                pack[i], fits[i] = new_pos, new_fit

        # Refresh the three leaders.
        order = np.argsort(fits)
        alpha, beta, delta = pack[order[0]].copy(), pack[order[1]].copy(), pack[order[2]].copy()
        cur_best = fits[order[0]]
        history.append(cur_best)

        # Convergence check.
        if cur_best < best_fit * (1 - improve_threshold):
            best_fit = cur_best
            no_improve = 0
        else:
            no_improve += 1
        if verbose:
            print(f"[GWO] iter {t}  best RMSE = {cur_best:.4f}")
        if no_improve >= convergence_patience:
            if verbose:
                print(f"[GWO] converged at iter {t} (patience {convergence_patience})")
            break

    return alpha, history


# ===========================================================================
# Whale Optimisation Algorithm
# ===========================================================================

def woa(fitness_fn: Callable[[np.ndarray], float],
        lb: np.ndarray = DEFAULT_LB,
        ub: np.ndarray = DEFAULT_UB,
        n_agents: int = 10,
        n_iters: int = 20,
        b: float = 1.0,
        convergence_patience: int = 5,
        improve_threshold: float = 0.01,
        seed: int = 42,
        verbose: bool = True) -> Tuple[np.ndarray, List[float]]:
    """
    Standard continuous Whale Optimisation Algorithm.

    At each iteration every whale picks between three behaviours:
        * Encircle the current best (exploitation, |A| < 1).
        * Random search relative to a random whale (exploration, |A| >= 1).
        * Logarithmic spiral attack toward the best (fine-tuning).

    The ``b`` parameter controls the spiral shape; 1.0 is the canonical value.
    Convergence criterion mirrors the GWO one above for consistency.
    """
    rng = np.random.default_rng(seed)
    dim = len(lb)

    whales = lb + rng.random((n_agents, dim)) * (ub - lb)
    fits = np.array([fitness_fn(w) for w in whales])

    best_idx = int(np.argmin(fits))
    leader = whales[best_idx].copy()
    best_fit = fits[best_idx]
    history: List[float] = [best_fit]
    no_improve = 0

    if verbose:
        print(f"[WOA] iter 0  best RMSE = {best_fit:.4f}")

    for t in range(1, n_iters + 1):
        a = 2 - 2 * t / n_iters

        for i in range(n_agents):
            r = rng.random()
            A = 2 * a * r - a
            C = 2 * r
            p = rng.random()          # choose branch
            l = rng.uniform(-1, 1)    # spiral parameter

            if p < 0.5:
                if abs(A) < 1:
                    # Encircle the current best (exploitation).
                    D = np.abs(C * leader - whales[i])
                    new_pos = leader - A * D
                else:
                    # Random search relative to a random whale (exploration).
                    rand_whale = whales[rng.integers(n_agents)]
                    D = np.abs(C * rand_whale - whales[i])
                    new_pos = rand_whale - A * D
            else:
                # Logarithmic spiral toward the best.
                D = np.abs(leader - whales[i])
                new_pos = D * np.exp(b * l) * np.cos(2 * np.pi * l) + leader

            new_pos = np.clip(new_pos, lb, ub)
            new_fit = fitness_fn(new_pos)
            if new_fit < fits[i]:
                whales[i], fits[i] = new_pos, new_fit

        cur_best_idx = int(np.argmin(fits))
        cur_best = fits[cur_best_idx]
        if cur_best < best_fit:
            leader = whales[cur_best_idx].copy()

        history.append(cur_best)

        if cur_best < best_fit * (1 - improve_threshold):
            best_fit = cur_best
            no_improve = 0
        else:
            no_improve += 1

        if verbose:
            print(f"[WOA] iter {t}  best RMSE = {cur_best:.4f}")
        if no_improve >= convergence_patience:
            if verbose:
                print(f"[WOA] converged at iter {t} (patience {convergence_patience})")
            break

    return leader, history
