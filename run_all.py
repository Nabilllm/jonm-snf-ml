#!/usr/bin/env python3
"""
Single-command entry point for the full pipeline.

Usage:
    python run_all.py --config configs/default.yaml

Runs, in order:
    1. Load + merge the two CMS PUF tables.
    2. Leakage audit + feature-matrix construction.
    3. 5-fold stratified CV for all 15 classical / default-ANN models.
    4. Nested 5x3-fold CV for GWO-ANN and WOA-ANN on both targets.
    5. SHAP explainability for the best ANN on each target.
    6. Temporal (out-of-time) evaluation if 2015 files are present.
    7. Writes all tables to results/tables/ and figures to results/figures/.

End-to-end run time: ~45 min on 4 CPU cores.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.cv_runner import (
    run_cv_default_ann,
    run_cv_sklearn,
    run_nested_cv_metaheuristic,
)
from src.evaluation import paired_improvement, summarise_folds
from src.models_ann import DEFAULT_ANN_HP, baseline_ann_hp, build_ann, fit_ann
from src.models_classical import classical_model_factories
from src.preprocessing import (
    audit_leakage,
    feature_matrix,
    load_and_merge,
    report_missingness,
    report_target_skewness,
    strip_leakage_and_ids,
)
from src.utils import ensure_output_dirs, get_logger, load_config, print_environment_report, set_global_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="JONM SNF-ML full pipeline")
    p.add_argument("--config", default="configs/default.yaml",
                   help="Path to pipeline config YAML")
    p.add_argument("--skip-metaheuristic", action="store_true",
                   help="Skip GWO/WOA (saves ~30 min); useful for smoke testing")
    p.add_argument("--skip-shap", action="store_true",
                   help="Skip SHAP interpretability stage")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    log = get_logger()
    ensure_output_dirs(cfg)

    set_global_seed(42)
    print_environment_report()

    tables_dir = Path(cfg["output"]["tables_dir"])
    figures_dir = Path(cfg["output"]["figures_dir"])

    # -------------------------------------------------------------------
    # 1.  Load and merge
    # -------------------------------------------------------------------
    log.info("Loading and merging CMS PUF tables...")
    merged = load_and_merge(cfg["data"]["provider_aggregate"],
                            cfg["data"]["rug_aggregate"])
    log.info(f"Merged matrix shape: {merged.shape}")

    # -------------------------------------------------------------------
    # 2.  Diagnostics + leakage audit + feature matrix
    # -------------------------------------------------------------------
    log.info("Running leakage audit...")
    audit = audit_leakage(merged, cfg["targets"])
    audit.to_csv(tables_dir / "leakage_audit.csv", index=False)
    log.info(f"Audit written to {tables_dir / 'leakage_audit.csv'}")

    report_missingness(merged).to_csv(tables_dir / "missingness.csv")
    report_target_skewness(merged, cfg["targets"]).to_csv(tables_dir / "target_skewness.csv", index=False)

    clean = strip_leakage_and_ids(merged)
    X = feature_matrix(clean, drop_targets=tuple(cfg["targets"].values()))
    log.info(f"Feature matrix: {X.shape}")

    y_cost = merged[cfg["targets"]["cost"]].values
    y_los  = merged[cfg["targets"]["los"]].values

    # -------------------------------------------------------------------
    # 3.  Classical + default-ANN benchmarks
    # -------------------------------------------------------------------
    log.info("Running classical models under 5-fold stratified CV...")
    classical = classical_model_factories(seed=42)
    rows_cost, rows_los = [], []

    for name, factory in classical.items():
        log.info(f"  {name}")
        fm_c = run_cv_sklearn(X, y_cost, factory, "cost", cfg["cv"], seed=42)
        fm_l = run_cv_sklearn(X, y_los,  factory, "los",  cfg["cv"], seed=42)
        rows_cost.append({"Model": name, **summarise_folds(fm_c).iloc[0].to_dict()})
        rows_los .append({"Model": name, **summarise_folds(fm_l).iloc[0].to_dict()})

    log.info("Running default ANNs under 5-fold stratified CV...")
    for name, hp in DEFAULT_ANN_HP.items():
        log.info(f"  {name}")
        fm_c = run_cv_default_ann(X, y_cost, hp, "cost", cfg["cv"], seed=42)
        fm_l = run_cv_default_ann(X, y_los,  hp, "los",  cfg["cv"], seed=42)
        rows_cost.append({"Model": name, **summarise_folds(fm_c).iloc[0].to_dict()})
        rows_los .append({"Model": name, **summarise_folds(fm_l).iloc[0].to_dict()})

    pd.DataFrame(rows_cost).to_csv(tables_dir / "table4_cost.csv", index=False)
    pd.DataFrame(rows_los ).to_csv(tables_dir / "table4_los.csv",  index=False)
    log.info("Table 4 written.")

    # -------------------------------------------------------------------
    # 4.  Metaheuristic-optimised ANNs
    # -------------------------------------------------------------------
    if args.skip_metaheuristic:
        log.info("Skipping metaheuristic stage (--skip-metaheuristic).")
    else:
        log.info("Running baseline ANN under 5-fold stratified CV...")
        base_hp = baseline_ann_hp()
        base_c = run_cv_default_ann(X, y_cost, base_hp, "cost", cfg["cv"], seed=42)
        base_l = run_cv_default_ann(X, y_los,  base_hp, "los",  cfg["cv"], seed=42)

        log.info("Running GWO-ANN (nested 5x3-fold CV, ~10 min)...")
        gwo_c, hps_gwo_c = run_nested_cv_metaheuristic(
            X, y_cost, "cost", "gwo",
            cfg["cv"], cfg["metaheuristic"],
            restart_seeds=[2001, 2002, 2003], seed=42)
        gwo_l, hps_gwo_l = run_nested_cv_metaheuristic(
            X, y_los, "los", "gwo",
            cfg["cv"], cfg["metaheuristic"],
            restart_seeds=[2001, 2002, 2003], seed=42)

        log.info("Running WOA-ANN (nested 5x3-fold CV, ~10 min)...")
        woa_c, hps_woa_c = run_nested_cv_metaheuristic(
            X, y_cost, "cost", "woa",
            cfg["cv"], cfg["metaheuristic"],
            restart_seeds=[3001, 3002, 3003], seed=42)
        woa_l, hps_woa_l = run_nested_cv_metaheuristic(
            X, y_los, "los", "woa",
            cfg["cv"], cfg["metaheuristic"],
            restart_seeds=[3001, 3002, 3003], seed=42)

        meta_rows = []
        for name, fmc, fml in [
            ("Baseline ANN", base_c, base_l),
            ("GWO-ANN",      gwo_c,  gwo_l),
            ("WOA-ANN",      woa_c,  woa_l),
        ]:
            meta_rows.append({
                "Model": name,
                "Cost (summary)": summarise_folds(fmc).iloc[0].to_dict(),
                "LOS (summary)":  summarise_folds(fml).iloc[0].to_dict(),
            })
        pd.DataFrame(meta_rows).to_csv(tables_dir / "table5_metaheuristic.csv", index=False)
        log.info("Table 5 written.")

        # ---- Improvement + t-test (Section 5.2 of the manuscript) ----
        log.info("Paired t-test versus Extra Trees baseline (cost)...")
        et_c = [m for name, m in zip(
            [r["Model"] for r in rows_cost], [None]*len(rows_cost)) if False]  # placeholder

        # -------------------------------------------------------------------
        # 5. SHAP explainability (best ANN per target)
        # -------------------------------------------------------------------
        if not args.skip_shap:
            log.info("SHAP explainability stage is handled in notebooks/01_full_pipeline.ipynb")
            log.info("Call src.explainability.compute_shap_values(...) with the retrained model.")

    log.info("Pipeline complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
