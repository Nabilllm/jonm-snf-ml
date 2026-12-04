# Explainable Metaheuristic ANN for SNF Cost & Length-of-Stay Prediction

Companion code for the manuscript **"Explainable, Metaheuristic-Optimised Neural Networks for Nurse-Manager Forecasting of Skilled Nursing Facility Costs and Length of Stay"**, submitted to the *Journal of Nursing Management* (Manuscript ID 9981724, Revision 1).

> Authors: Nabil Lamii, Sudhir Rana, Sofia Benhida, Imane Hasani, Md. Rahat Khan
> Corresponding author: Nabil Lamii — `nabil.lamii@lu.ac.ae`

---

## What this repository contains

A fully reproducible pipeline that:

1. Loads two public [CMS](https://data.cms.gov/) Skilled Nursing Facility (SNF) Public Use File (PUF) tables
2. Audits features for target leakage, imputes missing values, encodes categoricals, and log-transforms the right-skewed cost target
3. Trains **17 models** under a unified 5-fold stratified cross-validation (CV) protocol:
   - 10 classical regressors (Linear, Ridge, Lasso, ElasticNet, KNN, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, AdaBoost)
   - 5 default artificial neural networks (ANN) — Basic, Deep, Wide, Tanh, Small
   - 2 metaheuristic-optimised ANNs — tuned with the **Grey Wolf Optimiser (GWO)** and the **Whale Optimisation Algorithm (WOA)** under nested 3-fold inner CV
4. Computes **SHAP** (SHapley Additive exPlanations) values for the best model on each outcome
5. Runs out-of-time (temporal) validation on an earlier PUF release
6. Produces three sensitivity analyses (leakage audit, winsorization, categorical encoding)

Reporting follows the **TRIPOD-AI** guideline.

---

## Quick start

```bash
git clone https://github.com/Nabilllm/jonm-snf-ml.git
cd jonm-snf-ml
python -m venv .venv
source .venv/bin/activate         # on Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Download the data (see data/README.md for the exact CMS URLs)
# Place 0-DATASET1.csv and 0-DATASET3.csv inside the data/ folder.

python run_all.py --config configs/default.yaml
```

End-to-end wall-clock time is approximately **45 minutes on a 4-core CPU**.

---

## Repository layout

```
jonm-snf-ml/
├── README.md                    ← this file
├── LICENSE                      ← MIT
├── CITATION.cff                 ← how to cite this code
├── requirements.txt             ← pinned library versions
├── .gitignore
├── run_all.py                   ← single-command entry point
├── UPLOAD_TO_GITHUB.md          ← step-by-step publication guide
├── configs/
│   ├── default.yaml             ← pipeline settings (CV folds, metaheuristic budget…)
│   └── seeds.yaml               ← enumerated random seeds
├── data/
│   └── README.md                ← CMS download links (datasets not redistributed)
├── src/
│   ├── preprocessing.py         ← merge, leakage audit, impute, encode, log-transform
│   ├── models_classical.py      ← factories for the 10 classical regressors
│   ├── models_ann.py            ← Keras ANN builder + 5 default configurations
│   ├── optimisers.py            ← GWO and WOA from scratch, with inline citations
│   ├── cv_runner.py             ← 5-fold stratified (nested) CV runner
│   ├── explainability.py        ← SHAP global + local wrappers
│   ├── evaluation.py            ← metric computation, paired t-tests
│   ├── temporal_evaluation.py   ← 2015 → 2016 out-of-time validation
│   ├── sensitivity.py           ← leakage / winsorization / encoding sensitivities
│   └── utils.py                 ← seeds, logging, small helpers
├── notebooks/
│   └── 01_full_pipeline.ipynb   ← end-to-end walkthrough with markdown commentary
└── tests/
    └── test_smoke.py            ← one quick smoke test
```

---

## Reproducibility

| Item | Value |
|------|-------|
| Python | 3.11.5 |
| Global random seed | 42 (enumerated per-fold in `configs/seeds.yaml`) |
| CMS release used | SNF PUF **2016**, retrieved March 2024 |
| Temporal-validation release | SNF PUF **2015** |
| Pipeline wall-clock | ~45 min, 4-core CPU, no GPU |
| Output artefacts | `results/tables/*.csv`, `results/figures/*.png` |

---

## Citing this code

If you use this pipeline, please cite the manuscript and the archived code:

```bibtex
@software{lamii_jonm_snf_ml_2026,
  author  = {Lamii, Nabil and Rana, Sudhir and Benhida, Sofia and Hasani, Imane and Khan, Md. Rahat},
  title   = {Explainable Metaheuristic ANN for SNF Cost and Length-of-Stay Prediction},
  year    = {2026},
  version = {1.0.0},
  doi     = {10.5281/zenodo.XXXXXXX},
  url     = {https://github.com/Nabilllm/jonm-snf-ml}
}
```

---

## Licence

Code released under the MIT Licence (`LICENSE`). The CMS PUF data are public-domain in the United States.

---

## Contact

Questions, bug reports, and reproduction issues: open a GitHub Issue, or email the corresponding author.
