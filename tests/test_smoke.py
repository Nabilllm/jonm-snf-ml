"""
Minimal smoke test — makes sure every module imports and the GWO/WOA
optimisers converge on a trivial 2-D fitness function.

Run with:
    pytest tests/
"""

from __future__ import annotations

import numpy as np

from src.models_classical import classical_model_factories
from src.optimisers import gwo, woa


def test_classical_factories_instantiate():
    factories = classical_model_factories()
    assert len(factories) == 10
    for name, factory in factories.items():
        model = factory()
        assert hasattr(model, "fit")
        assert hasattr(model, "predict")


def test_gwo_converges_on_sphere():
    """GWO should find near-zero minimum of the sphere function in 2-D."""
    sphere = lambda x: float(np.sum(x ** 2))
    best, history = gwo(sphere, lb=np.array([-5.0, -5.0]), ub=np.array([5.0, 5.0]),
                        n_agents=8, n_iters=30, seed=0, verbose=False)
    assert history[-1] < 0.5, f"GWO failed to converge: final = {history[-1]}"


def test_woa_converges_on_sphere():
    sphere = lambda x: float(np.sum(x ** 2))
    best, history = woa(sphere, lb=np.array([-5.0, -5.0]), ub=np.array([5.0, 5.0]),
                        n_agents=8, n_iters=30, seed=0, verbose=False)
    assert history[-1] < 0.5, f"WOA failed to converge: final = {history[-1]}"
