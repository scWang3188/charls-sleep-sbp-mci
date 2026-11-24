# Predicting incident cognitive impairment in CHARLS

**CityU SDSC6018 Healthcare Data Analytics · Group 3**

Shuchen Wang, Shuhan Tang, Junshen Liang, Yuxin Zhang and Xupeng Jiang

Did sleep duration and systolic blood pressure (SBP) measured in 2011 and 2013 improve prediction beyond the measurements taken in 2015? Among 2,986 participants without study-defined impairment in 2015, 443 (14.8%) met the definition in 2018. Adding the earlier measurements changed AUROC by **+0.00005 for logistic regression** and **+0.00223 for XGBoost**. Both paired 95% confidence intervals included zero. The earlier measurements added little to the models’ ability to distinguish who would develop impairment in this cohort. [Model results, confidence intervals and figures](Results/member5/member5_analysis_report.md)

## Who was included?

Of the 16,931 people interviewed in 2011 at age 45 or older, 4,205 had sleep and SBP measurements from all three waves and cognitive scores in both 2015 and 2018. We set aside 829 people from reference households and excluded another 390 who already met the impairment definition in 2015. This left **2,986 people from 2,397 households** for model evaluation.

People who entered the models were younger at study entry, on average, than those excluded (57.1 vs 59.5 years). Women made up 44.1% of those included and 52.7% of those excluded. The comparison tables show how many people contributed to each estimate and break down exclusions by reason. [Participant flowchart](Results/Figure1%20participant_flowchart.png) · [Included and excluded participants](Results/cohort_comparison.md)

## Study design

- **Outcome.** We added the orientation and serial-sevens scores (0–9 points). A separate reference sample supplied a cutoff for each baseline age group. A new case scored above that cutoff in 2015 and at or below it in 2018. This score defines the outcome for this study. [Outcome definition and reference sample](Results/member_2analysis_report.md)
- **Models.** Logistic regression and XGBoost each have two versions. One uses sleep and SBP from 2015. The other adds those measurements from 2011 and 2013. We used the same participants and 2015 covariates for both versions. A three-wave GRU provided an exploratory comparison. [Tabular models](Results/member3/member3_analysis_report.md) · [GRU model and inputs](Member4_GRU/CHARLS_GRU_Colab.ipynb)
- **Evaluation.** All five models used the same five outer folds, with each household kept in one fold. Three inner folds were used for tuning. The main results pool one held-out prediction per person and use 2,000 paired household bootstrap samples for the within-model comparisons. A separate table compares training and validation AUROC across the five folds. [Pooled metrics](Results/member5/pooled_performance.csv) · [Training and validation AUROC](Results/member5/training_validation.csv)

## Reproduce the model comparison

From the repository root, run the following command to regenerate the evaluation tables and plots from the saved predictions.

```bash
python code/member5_evaluation.py
```

The evaluation uses Python 3.12, NumPy, pandas, scikit-learn and Matplotlib. The notebook displays the same results using Jupyter and Jinja2. The analysis report lists the versions used. [Evaluation notebook](code/member5_evaluation.ipynb) · [Run details](Results/member5/member5_analysis_report.md#reproduce-the-results)

## Rebuild the analysis from survey data

The raw inputs are Harmonized CHARLS Version D and the 2011, 2013 and 2015 health survey files. Access to the original files is managed by CHARLS. The repository contains the analysis inputs and variable documentation. [Data directory](data) · [Codebooks](codebook)

| Step | Run and inputs | What it produces |
| --- | --- | --- |
| 1. Extract candidates (Member 1) | Set `CHARLS_DATA_DIR` to the folder containing `H_CHARLS_D_Data.dta` and the extracted wave folders. If the 2011 health file is elsewhere, set `CHARLS_SLEEP_2011` to its path. Run [population_selection.ipynb](code/population_selection.ipynb). | The notebook writes `CHARLS_SLEEP_SBP_MCI_DATA.csv` in its working directory. The archived file in `data/` contains the 4,205 candidates. |
| 2. Define the outcome (Member 2) | Run [member2_outcome_covariates_FINAL.ipynb](code/member2_outcome_covariates_FINAL.ipynb) with the candidate CSV and `data/reference_pool.csv`. | The notebook writes `member2_final_outputs/` in its working directory, including the candidate exclusion flags, prediction cohort and age cutoffs. The modeling steps use the archived cohort in `data/` and cutoffs in `Results/`. |
| 3. Compare included and excluded participants | Run the command below with the same raw data and the candidate status file from step 2. | The script checks the candidate and final participant lists, then writes the [flow counts](Results/cohort_flow.csv), [flowchart](Results/Figure1%20participant_flowchart.png) and [characteristics tables](Results/cohort_comparison.md). |
| 4. Fit the models (Members 3 and 4) | For logistic regression and XGBoost, run `python code/member3_logit_xgboost.py`. For the GRU, run the [Colab notebook](Member4_GRU/CHARLS_GRU_Colab.ipynb) with the candidate, reference, prediction and cutoff CSVs. Upload the [saved fold assignments](Member4_GRU/CHARLS_Member4_GRU_results/shared_outer_folds.csv) with those inputs and select the full run. | The tabular-model outputs go to [Results/member3](Results/member3). The archived [GRU outputs](Member4_GRU/CHARLS_Member4_GRU_results) include its participant predictions and fold results. |
| 5. Evaluate all five models (Member 5) | Run the evaluation command above after both model outputs are in their repository locations. | [Results/member5](Results/member5) contains the comparison tables, ROC and precision–recall curves, calibration plot and bootstrap intervals. |

To reproduce the cohort comparison after step 2, supply the location of the notebook output on your machine. The script uses `CHARLS_DATA_DIR` and the optional `CHARLS_SLEEP_2011` from step 1.

```bash
python code/cohort_comparison.py --candidate-status /path/to/member2_final_outputs/all_candidates_with_outcome_status.csv
```

The outcome notebook uses pandas, NumPy and tabulate. Fitting the tabular models also requires scikit-learn and XGBoost. The GRU notebook uses PyTorch. When rebuilding in a fresh checkout, place the outputs from each step in the input locations shown above before running the next step.

### Measurement notes

Nightly sleep comes from item `da049` in each raw health file. Harmonized SBP uses the mean of readings 2 and 3, or readings 1 and 2 when the third reading is missing. The 2011 raw person ID uses a two-digit person number and needs a zero inserted before matching to the Harmonized ID. In the archived analysis CSVs, use household ID (`hhid`) and person number (`pn`) together to match participants. Medication items `da011s1`–`da011s3` were asked of respondents with diagnosed hypertension. Skipped items retain their missing values.
