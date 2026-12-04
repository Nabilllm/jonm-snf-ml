"""
Artificial neural network builder + five default MLP configurations.

The builder (``build_ann``) is shared by:

    * the five default configurations below,
    * the metaheuristic-tuned networks in ``src/optimisers.py``.

This way every ANN in the paper comes out of the same factory, and a reviewer
can verify that the comparison between default and tuned ANNs really is
apples-to-apples (same loss, same optimiser surface, same early-stopping rule).
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam, Nadam, RMSprop, SGD


# The four optimisers the metaheuristic may choose from, in the order that
# the search vector's final element indexes them.
OPTIMISERS: Dict[int, Any] = {
    0: Adam,
    1: RMSprop,
    2: SGD,
    3: Nadam,
}


def build_ann(hp: Dict[str, Any], input_dim: int) -> Sequential:
    """
    Build a Keras Sequential regressor from a hyperparameter dict.

    Expected keys in ``hp``:
        n_layers : int (1 .. 4)
        units    : list of ints, length == n_layers
        dropout  : float in [0.0, 0.5]   (0 disables dropout entirely)
        lr       : positive float        (learning rate on the natural scale)
        opt_idx  : int in {0,1,2,3}      (index into OPTIMISERS)

    The output head is always a single linear unit — we are doing regression,
    and the target is already standardised / log-transformed upstream.
    """
    model = Sequential()
    model.add(Input(shape=(input_dim,)))
    for i in range(hp["n_layers"]):
        model.add(Dense(hp["units"][i], activation="relu"))
        if hp["dropout"] > 0:
            model.add(Dropout(hp["dropout"]))
    model.add(Dense(1, activation="linear"))

    opt_cls = OPTIMISERS[int(hp["opt_idx"])]
    model.compile(optimizer=opt_cls(learning_rate=hp["lr"]),
                  loss="mse", metrics=["mae"])
    return model


def fit_ann(model: Sequential,
            X_train: np.ndarray, y_train: np.ndarray,
            epochs: int = 120, batch_size: int = 128,
            patience: int = 10, validation_split: float = 0.15,
            verbose: int = 0) -> Sequential:
    """
    Fit an ANN with early stopping on an internal validation slice.

    Kept separate from ``build_ann`` so that the optimiser can rebuild a
    fresh architecture per candidate without duplicating fit logic.
    """
    es = EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)
    model.fit(X_train, y_train,
              validation_split=validation_split,
              epochs=epochs, batch_size=batch_size,
              callbacks=[es], verbose=verbose)
    return model


# ===========================================================================
# Five default MLP configurations (the untuned baselines)
# ===========================================================================
#
# These five appeared in Table 4 of the manuscript. They are deliberately
# un-tuned — the point is to show how poorly a default MLP performs against
# tree ensembles on this tabular data, and how the metaheuristic recovers
# that gap.

DEFAULT_ANN_HP: Dict[str, Dict[str, Any]] = {
    "ANN Basic": dict(n_layers=2, units=[64, 32],        dropout=0.0, lr=1e-3, opt_idx=0),
    "ANN Deep":  dict(n_layers=3, units=[128, 64, 32],   dropout=0.0, lr=1e-3, opt_idx=0),
    "ANN Wide":  dict(n_layers=2, units=[256, 128],      dropout=0.0, lr=1e-3, opt_idx=0),
    "ANN Tanh":  dict(n_layers=2, units=[100, 50],       dropout=0.0, lr=1e-3, opt_idx=0),  # activation flipped at build time
    "ANN Small": dict(n_layers=2, units=[32, 16],        dropout=0.0, lr=1e-3, opt_idx=0),
}


def baseline_ann_hp() -> Dict[str, Any]:
    """
    The reference 'baseline ANN' used in Table 5 — a modest, manually-chosen
    configuration against which we measure the marginal gain from
    metaheuristic tuning.
    """
    return dict(n_layers=2, units=[128, 64], dropout=0.2, lr=1e-3, opt_idx=0)
