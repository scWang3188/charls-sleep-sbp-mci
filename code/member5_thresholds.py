"""Recover fold-specific operating thresholds from Member 3's selected inner models."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, precision_recall_curve, roc_auc_score

MODELS = ("logit_2015", "logit_repeated", "xgb_2015", "xgb_repeated")


def best_f1_threshold(y, probabilities):
    """Match the GRU rule: maximize inner OOF F1; choose the higher threshold on ties."""
    precision, recall, thresholds = precision_recall_curve(y, probabilities)
    numerator = 2 * precision[:-1] * recall[:-1]
    f1 = numerator / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    best = np.flatnonzero(np.isclose(f1, f1.max(), rtol=0, atol=1e-12))[-1]
    return float(thresholds[best])


def recover_thresholds():
    """Use the upstream fold, preprocessing and estimator implementations without re-tuning."""
    import member3_logit_xgboost as upstream

    cohort, _ = upstream.load_cohort()
    selected = pd.read_csv(upstream.OUT / "selected_hyperparameters.csv").set_index(
        ["model", "outer_fold"]
    )
    expected = {(model, fold) for model in MODELS for fold in range(upstream.OUTER_K)}
    if not selected.index.is_unique or set(selected.index) != expected:
        raise ValueError("The selected hyperparameters must have one row per model and outer fold.")
    rows = []
    for model in MODELS:
        logistic = model.startswith("logit")
        kind = "logistic" if logistic else "xgboost"
        exposures = upstream.SINGLE_EXPOSURES if model.endswith("2015") else upstream.REPEATED_EXPOSURES
        for fold in range(upstream.OUTER_K):
            choice = selected.loc[(model, fold)]
            params = (
                {"C": float(choice.C)}
                if logistic
                else {
                    "max_depth": int(choice.max_depth),
                    "learning_rate": float(choice.learning_rate),
                    "n_estimators": int(choice.n_estimators),
                    "min_child_weight": int(choice.min_child_weight),
                }
            )
            train = cohort.loc[cohort["outer_fold"].ne(fold)].reset_index(drop=True)
            y = train["y"].to_numpy()
            inner_prob = np.full(len(train), np.nan)
            assignments = np.zeros(len(train), dtype=int)
            aucs, briers = [], []
            for inner, (fit, valid) in enumerate(upstream.inner_splits(train, fold)):
                fit_rows, valid_rows = train.iloc[fit], train.iloc[valid]
                if set(fit_rows.household_key) & set(valid_rows.household_key):
                    raise ValueError("A household spans an inner training and validation set.")
                prep = upstream.FoldPreprocessor(exposures + upstream.NUM_COVARIATES).fit(fit_rows)
                seed = upstream.SEED + 1000 + 100 * fold + inner
                estimator = upstream.make_estimator(kind, params, seed)
                estimator.fit(prep.transform(fit_rows), y[fit])
                prob = estimator.predict_proba(prep.transform(valid_rows))[:, 1]
                inner_prob[valid] = prob
                assignments[valid] += 1
                aucs.append(roc_auc_score(y[valid], prob))
                briers.append(brier_score_loss(y[valid], prob))
            if not np.all(assignments == 1) or not np.isfinite(inner_prob).all():
                raise ValueError(
                    "Each outer-training participant needs exactly one inner OOF probability."
                )
            rows.append(
                {
                    "model": model,
                    "outer_fold": fold,
                    "threshold": best_f1_threshold(y, inner_prob),
                    "inner_n": len(y),
                    "inner_events": int(y.sum()),
                    "inner_mean_auroc": np.mean(aucs),
                    "archived_inner_auroc": choice.inner_mean_auroc,
                    "inner_mean_brier": np.mean(briers),
                    "archived_inner_brier": choice.inner_mean_brier,
                }
            )
        print(f"Recovered five training-only thresholds for {model}.", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="CSV destination for the 20 thresholds."
    )
    args = parser.parse_args()
    result = recover_thresholds()
    result.to_csv(args.output, index=False)
    for metric in ("auroc", "brier"):
        error = result[f"inner_mean_{metric}"] - result[f"archived_inner_{metric}"]
        print(f"Largest absolute archived inner {metric} difference: {error.abs().max():.9g}")
