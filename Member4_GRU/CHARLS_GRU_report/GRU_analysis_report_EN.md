# GRU — Cognitive Impairment Prediction

CHARLS | Member 4 GRU | Member 2 final labels | Full nested cross-validation | 18 November 2026

This analysis used three waves of sleep and blood pressure records to predict study-defined cognitive impairment in 2018. The GRU showed some ability to rank risk in internal validation. Predictions were higher than observed event rates in high-score groups. The report explains the model, sample, prediction results and training performance.

## 1. Method

### 1.1 Prediction target and labels

The target was new study-defined cognitive impairment during 2015–2018. Member 2 combined orientation and serial-seven scores to give a total from 0 to 9. Each age-group cutoff was the 2015 mean in a separate reference sample minus one standard deviation. Included people scored above their cutoff in 2015. Their label was 1 if the 2018 score was at or below the same cutoff based on baseline age. The remaining included people had a label of 0. The 2018 cognition score defined the follow-up outcome.

### 1.2 How the GRU uses the data

Each person had three time points: 2011, 2013 and 2015. Each time point contained sleep duration and systolic blood pressure. The network used one GRU layer. At each step, it updated a hidden state using the current values and information kept from the previous step. Gates controlled how much information was kept or updated. The final hidden state summarized the three waves. It was joined with 2015 covariates, including age, sex, education, BMI, depression score and baseline cognition. A small classification network then produced a score from 0 to 1. Higher scores indicated higher estimated event risk.

Data preparation was fitted separately within each training set. Missing numeric covariates were filled with training medians, with extra columns marking missing values. Categories were coded as 0/1 columns, including a separate missing category. Sleep, blood pressure and numeric covariates were scaled using training data. The same fitted rules were then applied to validation people.

### 1.3 Training, tuning and outer validation

Households were divided into five outer folds, with family members kept together. Each round trained on four folds and predicted the remaining fold. After five rounds, every person had one out-of-fold (OOF) prediction from a model trained without that person or their household. This kept each household separate from the training data used for its prediction.

Three inner folds within each outer training set compared eight settings: 8 or 16 hidden units, dropout of 0 or 0.2, and positive-class weighting on or off. Dropout randomly removed some hidden-unit outputs during training. Class weighting gave more weight to event cases in the loss. Mean inner AUROC selected the setting, with Brier used to break ties. Early stopping used separate households within the inner training data. Training stopped after 15 epochs without improvement in early-stop loss, up to a limit of 150 epochs. The median of the three best epoch counts set the final outer training length. The five final models used 38–45 epochs.

### 1.4 Decision rules and evaluation

The selected setting's inner OOF predictions were used to choose the threshold with the highest F1 score. A tie was resolved by choosing the higher threshold. Scores at or above the threshold gave a positive prediction. Each outer model could therefore use a different threshold; values ranged from 0.156 to 0.595. AUROC, AP and Brier used continuous scores. Sensitivity, specificity and F1 used the classes chosen at each fold's threshold. The 95% confidence intervals in Table 2 used 2,000 household samples drawn with replacement, keeping fitted models, predictions and thresholds fixed.

## 2. Sample flow

**Table 1. Study sample**

| Stage | Value |
| --- | --- |
| Candidate participants | 4,205 |
| Excluded: reference households | 829 |
| Excluded: baseline impairment | 390 |
| Final participants | 2,986 |
| Final households | 2,397 |
| New events in 2018 | 443 |
| Event rate | 14.84% |

Exclusions were applied in the order shown.

The process started with 4,205 candidates. First, 829 people from reference households were excluded. This kept the people used to define cognition cutoffs separate from the model sample. Next, 390 people who already met the impairment cutoff in 2015 were excluded. The final sample had 2,986 people from 2,397 households, with 443 events and 2,543 non-events. The event rate was 14.84%. The two exclusions in Table 1 were applied in order, and the 443 events were part of the final sample.

## 3. Main results

**Table 2. Performance from pooled OOF predictions**

| Metric | Estimate | 95% CI |
| --- | --- | --- |
| AUROC (pooled OOF) | 0.677 | 0.650–0.702 |
| Average precision (AP) | 0.253 | 0.223–0.289 |
| PR-AUC (trapezoidal) | 0.252 | 0.221–0.287 |
| Brier score | 0.134 | 0.126–0.142 |
| Sensitivity | 52.1% | 47.8%–56.9% |
| Specificity | 75.5% | 73.9%–77.1% |
| F1 score | 0.356 | 0.324–0.388 |

CI: confidence interval from 2,000 household bootstrap samples. Fitted models, predictions and thresholds were held fixed. Higher AUROC and AP indicate better ranking; lower Brier indicates lower probability error.

![Figure 1. Prediction performance](figures/figure_1_prediction_performance.png)

**Figure 1. Prediction performance.** All 2,986 participants have one outer out-of-fold (OOF) prediction. Left: ROC curve. Middle: precision-recall curve. Right: calibration in ten groups of similar size. Dashed lines show random ranking, the event rate and ideal calibration, respectively. The points show observed group values; uncertainty bands are not shown.

### 3.1 Risk ranking: AUROC

The ROC curve in the left panel of Figure 1 shows performance as the decision threshold changes. Its x-axis shows the fraction of non-events given a positive prediction. Its y-axis shows the fraction of events correctly found. AUROC summarizes the whole curve: 0.5 gives a reference for random ranking, and 1.0 means full separation. Pooled OOF AUROC was 0.677, with a 95% confidence interval of 0.650–0.702. This shows some ability to rank risk.

Mean fold AUROC was 0.711. It was calculated by finding AUROC in each of the five validation folds and then taking the mean. Pooled OOF AUROC was 0.677 and also compared people from different folds. Score scales differed across models, so the two summaries could differ. Table 2 and Figure 1 both use pooled OOF results.

### 3.2 Finding events: AP, sensitivity and F1

In the middle panel of Figure 1, recall is the share of all events that the model finds. Precision is the share of predicted positives that truly have an event. AP weights precision by increases in recall across thresholds; it was 0.253. The dashed line shows the sample event rate of 14.84%. Trapezoidal PR-AUC was 0.252. It uses straight lines between curve points to calculate the area. Each measure keeps its own name in the table.

At the thresholds chosen within training data, the model found 231 of 443 events and missed 212, giving sensitivity of 52.1%. It correctly labelled 1,920 of 2,543 non-events as negative, with 623 false positives, giving specificity of 75.5%. There were 854 positive predictions, of which 231 were true events. Precision at these thresholds was therefore 27.05%. F1 combines this precision and recall using their harmonic mean. Its value of 0.356 summarizes both under the chosen decision rules.

### 3.3 Probability estimates: calibration and Brier

The right panel of Figure 1 divides prediction scores into ten groups of similar size. Each point shows the group's mean prediction on the x-axis and its actual event rate on the y-axis. Points near the diagonal show closer agreement. Points below it show average risk overestimation. In the highest-score group, the mean prediction was 60.0% and the event rate was 25.8%. Across all people, the mean prediction was 19.98% and the event rate was 14.84%. The gap was especially large in the highest-score group.

Brier is calculated by squaring the difference between each prediction and its observed 0/1 label, then taking the mean. Lower values mean lower overall probability error. The score was 0.134. Both ranking and calibration affect Brier, so the three panels help explain the result together. The model provided some risk ranking and gave high probability estimates in high-score groups.

## 4. Training and validation checks

![Figure 2. Training and validation AUROC](figures/figure_2_training_validation.png)

**Figure 2. Training and validation AUROC.** Circles show outer validation AUROC. Squares show apparent training AUROC. Each line connects the two scores from one fold. Fold IDs follow the saved results (0–4). The lines show score differences and carry no confidence interval.

Each row in Figure 2 represents one outer fold. Grey squares show AUROC on the people used to train that model. Blue circles show AUROC on the people held out for that round. Training AUROC ranged from 0.742 to 0.762, and validation AUROC ranged from 0.700 to 0.721. The paired gaps were 0.031–0.052. Models performed better on the data used for fitting. Outer validation describes performance on households held out from fitting. Validation scores were fairly close across the five folds, with a clear gap from training scores.

Fold 0 had a mean prediction of 40.9% and an event rate of 14.9%. Mean predictions in the other four folds ranged from about 13.7% to 15.6%. Fold 0 used a positive loss weight of about 5.75; the other folds used 1. Class weighting may have contributed to this change in score level. Its chosen decision threshold was 0.595, while the other thresholds ranged from 0.156 to 0.226. These results show how ranking within folds, ranking across folds and classifying at a chosen threshold describe different parts of model performance.

Source: the full Member 4 GRU run, using Member 2's cohort and labels. The notebook draws both figures from the run results. Figure notes are kept in this report.
