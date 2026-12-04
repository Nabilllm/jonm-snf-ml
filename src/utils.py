"""
Small utilities shared across the pipeline.

Nothing fancy here — just:

- a seed-setter that nails down every stochastic library at once,
- a YAML config loader,
- a logger that writes both to the console and to a rolling log file.

Keeping these in one place means the rest of the code doesn't have to repeat
the same half-dozen imports and boilerplate in every module.
"""

from __future__ import annotations

import logging
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml


# ------------------------------------------------------------------
# Reproducibility
# ------------------------------------------------------------------

def set_global_seed(seed: int) -> None:
    """
    Seed every source of randomness we touch.

    Matters because:
      * Python's own ``random`` governs shuffle ties and some sklearn internals,
      * NumPy governs almost all our numerical sampling,
      * TensorFlow governs weight initialisation and dropout.

    PYTHONHASHSEED must be set in the environment *before* Python starts to
    make dictionary iteration order deterministic. We set it here as well,
    which only takes effect in child processes, but it also serves as an
    audit trail: a reader can see the seed value in the log.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf  # imported lazily so unit tests without TF still pass
        tf.random.set_seed(seed)
    except ImportError:
        pass


# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------

def load_config(path: str | Path) -> Dict[str, Any]:
    """Load a YAML config file into a plain dict."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def ensure_output_dirs(cfg: Dict[str, Any]) -> None:
    """Create the three results sub-folders if they don't already exist."""
    for key in ("tables_dir", "figures_dir", "models_dir"):
        Path(cfg["output"][key]).mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------
# Logging
# ------------------------------------------------------------------

def get_logger(name: str = "snf_ml", logfile: str | None = "results/pipeline.log") -> logging.Logger:
    """
    Return a logger that writes to stdout and (optionally) to a file.

    The same handler set is attached only once — repeated calls return the
    same logger with the same handlers so we don't end up double-printing
    inside the notebook.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s  %(levelname)s  %(message)s", "%H:%M:%S")

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    logger.addHandler(stream)

    if logfile:
        Path(logfile).parent.mkdir(parents=True, exist_ok=True)
        fileh = logging.FileHandler(logfile, mode="a", encoding="utf-8")
        fileh.setFormatter(fmt)
        logger.addHandler(fileh)

    return logger


# ------------------------------------------------------------------
# Version report
# ------------------------------------------------------------------

def print_environment_report() -> None:
    """Print a one-off version report for the top of a notebook or log."""
    import platform
    print(f"Python   : {platform.python_version()}")
    print(f"Platform : {platform.platform()}")
    for pkg in ("pandas", "numpy", "scipy", "sklearn", "tensorflow", "shap", "matplotlib"):
        try:
            mod = __import__(pkg)
            print(f"  {pkg:<12}: {getattr(mod, '__version__', 'unknown')}")
        except ImportError:
            print(f"  {pkg:<12}: NOT INSTALLED")
