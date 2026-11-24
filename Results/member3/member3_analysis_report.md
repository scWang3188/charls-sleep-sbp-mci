# Member 3 — Logistic regression and XGBoost

Household-grouped nested cross-validation on Member 2 labels. Outer folds are Member 4's shared folds. Imputation and tuning use training households only. Models are not class-weighted, so the saved values are predicted event probabilities.

## Sample

- Participants: **2,986**
- Households: **2,397**
- Events: **443** (14.84%)
- BMI values outside 10–100 set to missing before fold-wise imputation: **6**

## Feature sets

- 2015 single measurement: `sleep2015, r3systo` plus the 2015 covariates.
- Three-wave repeated measurement: `sleep2011, sleep2013, sleep2015, r1systo, r2systo, r3systo` plus the same 2015 covariates.
- Numeric missingness uses the training-fold median plus a missing indicator.
- Categorical missingness, including skip-pattern hypertension medication and activity items, is its own category.
- `cog_score_2018` and the age cutoffs are not features.

## Pooled out-of-fold scores

These are a sanity check. Member 5 owns the comparison figures and bootstrap intervals.

| Model | AUROC | Average precision | Brier |
| --- | ---: | ---: | ---: |
| logit_2015 | 0.710 | 0.296 | 0.117 |
| logit_repeated | 0.710 | 0.292 | 0.117 |
| xgb_2015 | 0.714 | 0.282 | 0.119 |
| xgb_repeated | 0.716 | 0.283 | 0.118 |

## How to read the files

- `oof_predictions.csv`: one row per person and four probabilities.
- `selected_hyperparameters.csv`: the setting chosen inside each outer training set.
- `fold_metrics.csv`: validation scores and apparent training AUROC for each outer fold.

A higher training AUROC than validation AUROC is expected. The gap is the overfitting check requested for this member.
