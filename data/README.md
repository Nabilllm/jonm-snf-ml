# Data

**The raw CMS files are NOT redistributed in this repository.** They remain the property of the U.S. Centers for Medicare & Medicaid Services and are redistributable under the terms stated on the CMS data portal. Please download them yourself from the official CMS Data Portal, then place the two CSVs in this `data/` folder.

---

## Primary analytical dataset (2016 release)

The study uses two complementary tables, both from the **Medicare Skilled Nursing Facility (SNF) Utilization & Payment Public Use File** series, calendar year 2016 release:

### 1. Provider Aggregate Report (`0-DATASET1.csv`)

- **Dataset name:** Medicare Skilled Nursing Facility Provider Aggregate Report
- **Reporting period:** 1 January 2016 – 31 December 2016
- **Claim maturity:** 18-month
- **Direct landing page:**
  https://data.cms.gov/provider-summary-by-type-of-service/medicare-fee-for-service-public-use-files/medicare-skilled-nursing-facility-provider-aggregate-report
- **CMS Data Portal (search-based entry):**
  https://data.cms.gov/ → search "Skilled Nursing Facility Provider Aggregate"
- **What to download:** the 2016 CSV release. Rename the file to `0-DATASET1.csv` and drop it into this folder.
- **Shape:** 13,845 rows × 33 columns.

### 2. Provider-by-RUG Aggregate Report (`0-DATASET3.csv`)

- **Dataset name:** Medicare Skilled Nursing Facility Provider-by-RUG Aggregate Report
- **Reporting period:** same as above
- **Direct landing page:**
  https://data.cms.gov/provider-summary-by-type-of-service/medicare-fee-for-service-public-use-files/medicare-skilled-nursing-facility-provider-rug-aggregate-report
- **What to download:** the 2016 CSV release. After download, summarise it to one-row-per-provider (see the preprocessing step in `src/preprocessing.py:build_rug_summary()`) and save as `0-DATASET3.csv`.
- **Shape (after summarisation):** 12,446 rows × 5 columns.

---

## Temporal-validation dataset (2015 release)

For the out-of-time evaluation reported in Section 5.8 of the manuscript:

### 3. Provider Aggregate Report, calendar year 2015

- **Direct landing page:** same base URL as (1); the 2015 release is listed in the dataset's version history (click "**Full Data Dictionary**" or "**All versions**" on the CMS portal page).
- **CMS Data Portal archive:** https://data.cms.gov/search?keywords=SNF%20Provider%20Aggregate
- **File placement:** rename to `DATASET1_2015.csv` and drop it into this folder.
- **Shape:** approximately 13,600 rows × 33 columns.

### 4. Provider-by-RUG Aggregate Report, calendar year 2015

- Same portal path as (2); choose the 2015 version from the version history.
- Rename to `DATASET3_2015.csv` and drop it into this folder.

---

## Methodological reference

The full PUF methodology (variable definitions, cell-suppression rules for cells with ≤ 10 beneficiaries, standardisation of payment adjustments) is documented in:

> CMS Office of Enterprise Data and Analytics. *Medicare Fee-For-Service Skilled Nursing Facility Utilization and Payment Public Use File: A Methodological Overview*. August 2018.
> Available at: https://data.cms.gov/

Keep a local copy of that PDF alongside the CSVs in this folder for reference.

---

## Expected file listing

After downloading, this folder should look like:

```
data/
├── README.md                        ← this file
├── 0-DATASET1.csv                   ← 2016 Provider Aggregate (primary)
├── 0-DATASET3.csv                   ← 2016 Provider-by-RUG (primary, summarised)
├── DATASET1_2015.csv                ← 2015 Provider Aggregate (temporal validation)
└── DATASET3_2015.csv                ← 2015 Provider-by-RUG (temporal validation)
```

If you only want to reproduce the main results, you need just the two 2016 files.

---

## Privacy note

The PUF data are **de-identified and facility-aggregated**. CMS suppresses any cell derived from 10 or fewer beneficiaries at source. No individual beneficiary can be identified from these files.
