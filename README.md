# Predicting Incident Cognitive Impairment Using Longitudinal Sleep Duration and Systolic Blood Pressure in CHARLS

Group 3 — Member 1: Data Extraction and Cohort Construction

## Overview

This repository contains the data extraction and cohort construction work for our group project, which aims to predict incident cognitive impairment (2015–2018) using longitudinal sleep duration and systolic blood pressure (SBP) from the China Health and Retirement Longitudinal Study (CHARLS).

## Repository Contents

| File | Description |
|---|---|
| `population_selection.ipynb` | Full pipeline: variable checks, data extraction, merging, eligibility screening, quality checks |
| `CHARLS_SLEEP_SBP_MCI_DATA.csv` | Final analytic cohort (4,205 respondents × 40 variables) |
| `CHARLS_codebook.xlsx` | Variable-by-variable documentation (definition, coding, source) |
| `participant_flowchart.png` | Participant flowchart with exclusion counts and reasons |

## Data Sources

- **Harmonized CHARLS Version D** (`H_CHARLS_D_Data.dta`): age, wave indicators, SBP, cognition items, and all Harmonized covariates
- **Raw wave files** (`health_status_and_functioning.dta`, 2011/2013/2015): sleep duration (item `da049`) and antihypertensive medication (item `DA011`, 2015)

CHARLS data are restricted-access. The raw data files are **not** included in this repository; access must be requested from the CHARLS team.

## Cohort Selection

| Step | Criteria | N |
|---|---|---|
| 0 | All respondents in Harmonized CHARLS D | 25,586 |
| 1 | Interviewed in 2011, aged ≥ 45 | 16,931 |
| 2 | Sleep duration available in 2011, 2013, 2015 | 10,799 |
| 3 | SBP available in 2011, 2013, 2015 | 6,715 |
| 4 | Cognitive scores available in 2015 and 2018 | **4,205** |

## Key Implementation Notes

- **Sleep duration** is not available in the Harmonized file; it is extracted from item `da049` in the raw wave files.
- **SBP** (`r1systo`–`r3systo`) is the mean of readings 2 and 3, or readings 1 and 2 when the third is missing (pre-computed in the Harmonized file).
- **2011 raw IDs** use an 11-digit format (2-digit person number) and are zero-padded to match the 12-digit Harmonized ID before merging.
- **Antihypertensive medication** comes from 2015 item DA011 (`s1` = Chinese medicine, `s2` = Western medicine, `s3` = none), asked only of respondents diagnosed with hypertension; recoded to 0/1 indicators with `NaN` for those not asked.
- All `read_stata` calls use `convert_categoricals=False` to keep numeric codes instead of value labels.
- When reading the CSV, use `dtype={"ID": str}` to preserve leading zeros in person IDs.
- Covariates are extracted as-is at the 2015 baseline; missing-value handling and encoding are done downstream (Member 2).

## Division of Labor (Group 3)

- **Member 1** (this repo section): data extraction, cohort construction, flowchart
- Member 2: outcome construction, reference sample, cutoffs, covariate processing
- Member 3: logistic regression and XGBoost
- Member 4: GRU
- Member 5: model evaluation and results integration
