# Member 2 — Outcome & Covariates (updated reference pool)

## Method
- Reference pool: 11,137 records in 7,453 households; age 45+ with valid 2015 orientation and serial sevens.
- Fixed seed 20261114: selected 1,491 / 7,453 households, generating 2,195 reference records.
- Score: 2015 orientation (0–4) + serial sevens (0–5); 2018 computed analogously.
- Age-specific cutoff = reference mean minus 1 sample standard deviation, five-year 2015-age groups; adjacent small cells combined to reach at least 30 reference records.
- Exclude candidates in reference households; exclude participants impaired at baseline (2015 score <= cutoff).
- Outcome = 1 if 2018 score <= fixed baseline-age cutoff, otherwise 0.
- Covariates are kept as observed, with no overall-sample imputation (modelers must fit imputation within training folds).

## Flow
- Full 2015 reference pool: **11,137 records**; **7,453 households**.
- Sampled reference: **2,195 records**; **1,491 households**.
- Member 1 predictor-complete candidate cohort: **4,205 participants**.
- Excluded due to reference-household membership: **829**.
- Excluded baseline impaired among remaining: **390**.
- Final model cohort: **2,986 participants** in **2,397 households**.
- Incident events 2015–2018: **443** (14.84%).

## Data quality / interpretation cautions
- Provided reference pool `ID` is float-style scientific notation and is NOT a reliable unique personal identifier; person `pn` is unavailable in reference pool. Household sampling uses `hhid`, not `ID`.
- All reference pool rows are retained. Identical visible rows may represent distinct household members whose ID was rounded in CSV. Do not deduplicate without an exact person key.
- The candidate file uses a distinct reconstructed participant ID from household ID + `pn`; original ID is preserved.
- The reference pool is age 45+ in 2015 (as supplied), while the longitudinal prediction cohort had age 45+ in 2011. This follows the stated reference eligibility but should be documented.
- The reference sample is 20% of households, not necessarily exactly 20% of persons.
- Reference cutoffs are operational indicators of cognitive impairment, NOT a clinical MCI diagnosis.
- Some covariates have questionnaire skip-pattern missingness; avoid imputing those without codebook inspection.
- The previous provisional outputs should not be mixed with these updated data and thresholds.

## Cutoff table

| age_group   |   age_lower |   age_upper |   n_reference |   mean_2015 |   sd_2015 |   cutoff |
|:------------|------------:|------------:|--------------:|------------:|----------:|---------:|
| 45-49       |          45 |          49 |            80 |     7       |   1.92912 |  5.07088 |
| 50-54       |          50 |          54 |           471 |     7.07219 |   1.87455 |  5.19764 |
| 55-59       |          55 |          59 |           410 |     6.86098 |   1.95116 |  4.90981 |
| 60-64       |          60 |          64 |           490 |     6.55306 |   2.17775 |  4.37532 |
| 65-69       |          65 |          69 |           367 |     6.75749 |   2.16114 |  4.59635 |
| 70-74       |          70 |          74 |           202 |     6.73267 |   2.13192 |  4.60075 |
| 75-79       |          75 |          79 |           116 |     6.12931 |   2.23619 |  3.89313 |
| 80-94       |          80 |          94 |            59 |     5.55932 |   2.78711 |  2.77221 |

## Selected missingness

| variable    |   missing_n |   total_n |   missing_pct |
|:------------|------------:|----------:|--------------:|
| ht_med2015  |        2008 |      2986 |         67.25 |
| ht_cm2015   |        2008 |      2986 |         67.25 |
| ht_none2015 |        2008 |      2986 |         67.25 |
| r3mdact_c   |        1511 |      2986 |         50.6  |
| r3ltact_c   |        1508 |      2986 |         50.5  |
| r3vgact_c   |        1507 |      2986 |         50.47 |
| r3rural2    |         191 |      2986 |          6.4  |
| r3diabe     |          69 |      2986 |          2.31 |
| r3hearte    |          50 |      2986 |          1.67 |
| r3stroke    |          24 |      2986 |          0.8  |
| r3mbmi      |          19 |      2986 |          0.64 |
| r3smoken    |           2 |      2986 |          0.07 |
