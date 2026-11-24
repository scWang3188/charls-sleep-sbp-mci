# Member 5 — Model evaluation and results integration

SDSC6018 Healthcare Data Analytics · Group 3

Adding the 2011 and 2013 sleep and systolic blood pressure measurements to the 2015 measurements changed AUROC by **+0.00005** for logistic regression and **+0.00223** for XGBoost. Both paired 95% intervals include zero. In this cohort, the earlier measurements showed little evidence of improved discrimination. The intervals allow for small gains or losses.

## Cohort and shared outer folds

We evaluated 2,986 participants from 2,397 households who were free of study-defined cognitive impairment at baseline. By 2018, 443 participants (14.84%) met the outcome definition. Each of the five models supplied one held-out probability per person. We matched both participant identifiers, household, outcome and outer fold against the shared split. Each household belonged to a single validation fold. The [participant comparison](../cohort_comparison.md) and [selection flowchart](../Figure1%20participant_flowchart.png) show how this cohort was selected.

| Outer fold | Participants | Households | Events | Event rate |
| --- | ---: | ---: | ---: | ---: |
| 0 | 605 | 480 | 70 | 11.57% |
| 1 | 607 | 480 | 104 | 17.13% |
| 2 | 586 | 479 | 93 | 15.87% |
| 3 | 597 | 479 | 99 | 16.58% |
| 4 | 591 | 479 | 77 | 13.03% |

[Fold audit](fold_audit.csv) · [Performance for each model and fold](fold_performance.csv)

## Pooled performance

All five models use the same 2015 covariates. The three-wave models add the earlier sleep and blood pressure measurements. AUROC is the primary metric. Average precision (AP) summarizes the stepwise precision–recall curve. The exported tables also give the trapezoidal PR area. Smaller Brier scores indicate smaller squared probability errors.

| Model | AUROC | AP | Brier | Sensitivity | Specificity | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression · 2015 | 0.7104 | 0.2956 | 0.1171 | 0.587 | 0.718 | 0.366 |
| Logistic regression · 3 waves | 0.7104 | 0.2923 | 0.1174 | 0.524 | 0.749 | 0.353 |
| XGBoost · 2015 | 0.7141 | 0.2819 | 0.1187 | 0.639 | 0.687 | 0.372 |
| XGBoost · 3 waves | 0.7163 | 0.2832 | 0.1184 | 0.587 | 0.728 | 0.373 |
| GRU · 3 waves (exploratory) | 0.7122 | 0.2915 | 0.1175 | 0.596 | 0.705 | 0.362 |

[Pooled results and confusion counts](pooled_performance.csv) · [Model-specific 95% intervals](performance_intervals.csv)

## Training and validation AUROC

For each model, we averaged training AUROC and held-out validation AUROC separately across the five outer folds, giving each fold equal weight. The pooled performance table above uses one held-out prediction per participant.

| Model | Mean training AUROC | Mean validation AUROC | Training minus validation |
| --- | ---: | ---: | ---: |
| Logistic regression · 2015 | 0.7358 | 0.7171 | 0.0187 |
| Logistic regression · 3 waves | 0.7349 | 0.7162 | 0.0188 |
| XGBoost · 2015 | 0.8213 | 0.7173 | 0.1041 |
| XGBoost · 3 waves | 0.8314 | 0.7193 | 0.1121 |
| GRU · 3 waves (exploratory) | 0.7550 | 0.7172 | 0.0378 |

Three-wave XGBoost had the largest drop from training to validation (0.8314 to 0.7193). The gap was also visible for 2015-only XGBoost (0.1041), compared with about 0.019 for either logistic regression model. Across all five models, mean validation AUROC ranged from 0.7162 to 0.7193. [Training and validation results](training_validation.csv)

## Three waves versus 2015 alone

We sampled whole households with replacement 2,000 times. In each draw, all five models were evaluated on the same participants with the same household multiplicities. The table gives the three-wave estimate minus the 2015-only estimate and the 2.5th and 97.5th percentiles of the within-draw differences. A negative Brier difference favors three waves.

| Model family | Δ AUROC [95% CI] | Δ AP [95% CI] | Δ Brier [95% CI] |
| --- | ---: | ---: | ---: |
| Logistic regression | +0.00005 [−0.00423, +0.00430] | −0.00328 [−0.01683, +0.00747] | +0.00031 [−0.00021, +0.00085] |
| XGBoost | +0.00223 [−0.00626, +0.01074] | +0.00128 [−0.01249, +0.01554] | −0.00034 [−0.00164, +0.00100] |

The intervals condition on the fitted predictions and operating thresholds. Variation from retraining, drawing new folds or extending eligibility to a 2015-only cohort would require separate analyses. [All paired differences](paired_differences.csv)

## Calibration and classification errors

![ROC, precision–recall and calibration curves for all five models](model_evaluation.png)

Three-wave XGBoost had the highest AUROC. Among its 299 highest-risk participants, it predicted an average risk of **43.2%**, while **91 participants (30.4%)** experienced the outcome. The 2015-only logistic model predicted **34.2%** in its own highest-risk decile and **33.8%** experienced the outcome. Each model defines its own deciles. [Calibration data](calibration_deciles.csv)

For each outer fold, we selected the threshold that maximized F1 on inner out-of-fold training predictions, choosing the higher threshold on ties. GRU thresholds were saved with the model. For the four tabular models, we reconstructed the thresholds with Member 3’s selected settings and folds. The logistic inner scores matched the archive to rounding. The largest absolute XGBoost discrepancies in mean inner AUROC and Brier were 0.00522 and 0.00097. Its classification results use the reconstructed thresholds. All probability metrics use the original held-out predictions. [Operating thresholds](operating_thresholds.csv) · [Sensitivity to fixed cutoffs](fixed_threshold_sensitivity.csv)

Sex and education subgroup results are descriptive. We report metrics for groups with at least 10 events and 10 non-events. Education category 3 contained 42 participants and zero events. The full-run GRU predictions and run summary both give pooled AUROC 0.7122. The separate Member 4 narrative reports 0.677. For the common-cohort comparison, we used the full-run predictions. [Subgroup counts and metrics](subgroup_performance.csv) · [GRU run summary](../../Member4_GRU/CHARLS_Member4_GRU_results/run_summary.json) · [Member 4 narrative](../../Member4_GRU/CHARLS_GRU_report/GRU_analysis_report_EN.md)

## Reproduce the results

Run the notebook or the following command from the repository root. The default uses the saved thresholds after verifying fingerprints for the inputs and threshold table. [Evaluation notebook](../../code/member5_evaluation.ipynb) · [Evaluation script](../../code/member5_evaluation.py)

```bash
python code/member5_evaluation.py
```

The reference run used Python 3.12, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.7.2 and Matplotlib 3.10.7. Jupyter/IPython and Jinja2 are used for notebook display. To regenerate the four tabular models’ thresholds, install XGBoost (3.4.1 for the reported refits) and append `--rebuild-thresholds`. This refits 60 inner models. The household bootstrap seed is 20301113. [Evaluation settings and input fingerprints](evaluation_summary.json) · [Threshold provenance](member3_inner_thresholds.json) · [Archived and refitted inner scores](member3_inner_thresholds.csv)
