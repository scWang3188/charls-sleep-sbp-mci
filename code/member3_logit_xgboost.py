"""Member 3 — logistic regression and XGBoost.

Predict incident cognitive impairment (Member 2 labels) with four models:

    logistic, 2015 single measurement
    logistic, three-wave repeated measurement
    XGBoost, 2015 single measurement
    XGBoost, three-wave repeated measurement

Outer folds are the household folds saved by Member 4, so later comparison
uses the same held-out households. Imputation, scaling, one-hot encoding and
hyperparameter choice are fit on the training households of each fold only.

Primary models are not class-weighted. Weighting would shift the probability
scale and make Brier scores hard to compare with the unweighted GRU run.
Member 5 computes the official ROC, PR, calibration and bootstrap figures
from the saved probabilities.

Interactive workflow: open and run `member3_logit_xgboost.ipynb` in this folder.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

def _project_root() -> Path:
    """Resolve repo root when run as a script or imported from a notebook."""
    here = Path(__file__).resolve().parent
    root = here.parent
    if (root / "data" / "prediction_dataset.csv").exists():
        return root
    alt = root / "charls-sleep-sbp-mci-main"
    if (alt / "data" / "prediction_dataset.csv").exists():
        return alt
    return root


ROOT = _project_root()
DATA_PATH = ROOT / "data" / "prediction_dataset.csv"
FOLD_PATH = ROOT / "Member4_GRU" / "CHARLS_Member4_GRU_results" / "shared_outer_folds.csv"
OUT = ROOT / "Results" / "member3"

SEED = 20261113
OUTER_K = 5
INNER_K = 3
BMI_BOUNDS = (10.0, 100.0)

# Same static covariates as the Member 4 GRU.
NUM_COVARIATES = ["r3agey", "r3mbmi", "r3cesd10", "r3iadlza", "cog_score_2015"]
CAT_COLUMNS = [
    "ragender", "raeducl", "r3mstat", "r3rural2", "r3higov", "r3hipriv",
    "r3smokev", "r3smoken", "r3drinkl", "r3vgact_c", "r3mdact_c", "r3ltact_c",
    "r3diabe", "r3hearte", "r3stroke", "ht_cm2015", "ht_med2015", "ht_none2015",
]
SINGLE_EXPOSURES = ["sleep2015", "r3systo"]
REPEATED_EXPOSURES = ["sleep2011", "sleep2013", "sleep2015", "r1systo", "r2systo", "r3systo"]

# Small grids. Inner mean AUROC selects the setting; lower inner Brier breaks ties.
LOGIT_GRID = [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)]
XGB_GRID = [
    {"max_depth": 2, "learning_rate": 0.10, "n_estimators": 200, "min_child_weight": 10},
    {"max_depth": 3, "learning_rate": 0.10, "n_estimators": 200, "min_child_weight": 10},
    {"max_depth": 2, "learning_rate": 0.05, "n_estimators": 400, "min_child_weight": 10},
    {"max_depth": 3, "learning_rate": 0.05, "n_estimators": 400, "min_child_weight": 20},
    {"max_depth": 2, "learning_rate": 0.10, "n_estimators": 200, "min_child_weight": 20},
    {"max_depth": 3, "learning_rate": 0.05, "n_estimators": 200, "min_child_weight": 5},
]


def canonical_digits(series, field):
    """Whole-number identifiers as text, without trailing '.0' or leading zeros."""
    values = series.astype("string").str.strip().str.replace(r"\.0+$", "", regex=True)
    if values.isna().any() or not values.str.fullmatch(r"\d+").all():
        raise ValueError(f"{field} needs complete whole-number IDs saved as text.")
    return values.str.lstrip("0").replace("", "0")


def load_cohort():
    """Eligible prediction rows joined to Member 4's shared household folds."""
    cohort = pd.read_csv(
        DATA_PATH,
        dtype={"ID": str, "hhid": str, "pn": str, "participant_id_repaired": str, "hhidpn": str},
    )
    folds = pd.read_csv(FOLD_PATH, dtype={"hhid": str, "pn": str, "participant_id_repaired": str})

    cohort = cohort.loc[cohort["eligible_prediction"].astype(str).str.lower().eq("true")].copy()
    cohort["household_key"] = canonical_digits(cohort["hhid"], "hhid")
    cohort["person_number"] = canonical_digits(cohort["pn"], "pn")
    cohort["participant_key"] = cohort["household_key"] + ":" + cohort["person_number"]
    if cohort["participant_key"].duplicated().any():
        raise ValueError("Each hhid and pn pair must identify one person.")

    folds = folds.copy()
    folds["participant_key"] = (
        canonical_digits(folds["hhid"], "fold hhid") + ":" + canonical_digits(folds["pn"], "fold pn")
    )
    keep = folds[["participant_key", "outer_fold", "label_signature"]].drop_duplicates("participant_key")
    merged = cohort.merge(keep, on="participant_key", how="left", validate="one_to_one")
    if merged["outer_fold"].isna().any():
        raise ValueError("Some eligible participants have no shared outer fold.")

    merged["outer_fold"] = merged["outer_fold"].astype(int)
    merged["y"] = pd.to_numeric(merged["incident_cognitive_impairment"]).astype(int)
    if set(merged["outer_fold"]) != set(range(OUTER_K)):
        raise ValueError(f"Expected outer folds 0–{OUTER_K - 1}.")
    if merged.groupby("household_key")["outer_fold"].nunique().max() != 1:
        raise ValueError("A household is split across outer folds.")

    bad_bmi = merged["r3mbmi"].notna() & ~merged["r3mbmi"].between(*BMI_BOUNDS)
    merged.loc[bad_bmi, "r3mbmi"] = np.nan

    summary = {
        "n": int(len(merged)),
        "households": int(merged["household_key"].nunique()),
        "events": int(merged["y"].sum()),
        "event_rate": float(merged["y"].mean()),
        "bmi_set_missing": int(bad_bmi.sum()),
        "label_signature": str(merged["label_signature"].iloc[0]),
    }
    expected = {"n": 2986, "households": 2397, "events": 443}
    for key, value in expected.items():
        if summary[key] != value:
            raise ValueError(f"{key} is {summary[key]}, expected {value}.")
    return merged, summary


class FoldPreprocessor:
    """Median fill, missing indicators, one-hot categories and scaling from one training fold."""

    def __init__(self, numeric_cols):
        self.numeric_cols = list(numeric_cols)

    def fit(self, train):
        numeric = train[self.numeric_cols].astype(float)
        medians = numeric.median().fillna(0.0)
        self.medians = medians
        self.scaler = StandardScaler().fit(numeric.fillna(medians))
        categories = self._categories(train)
        levels = [sorted(set(categories[:, j]) | {"__MISSING__"}) for j in range(categories.shape[1])]
        self.encoder = OneHotEncoder(
            categories=levels, handle_unknown="ignore", sparse_output=False, dtype=np.float64,
        )
        self.encoder.fit(categories)
        return self

    def transform(self, frame):
        numeric = frame[self.numeric_cols].astype(float)
        encoded = np.concatenate(
            [
                self.scaler.transform(numeric.fillna(self.medians)),
                numeric.isna().to_numpy(dtype=np.float64),
                self.encoder.transform(self._categories(frame)),
            ],
            axis=1,
        )
        if not np.isfinite(encoded).all():
            raise ValueError("Non-finite values after preprocessing.")
        return encoded

    @staticmethod
    def _categories(frame):
        # Integer codes only. '1' and '1.0' are the same category. Missing stays its own level,
        # including hypertension medication and activity items that were never asked.
        return frame[CAT_COLUMNS].astype("Int64").astype("string").fillna("__MISSING__").to_numpy(dtype=str)


def inner_splits(train, outer_fold):
    """Three household folds inside the outer training set. Members of one home stay together."""
    splitter = StratifiedGroupKFold(n_splits=INNER_K, shuffle=True, random_state=SEED + 100 + outer_fold)
    index = np.arange(len(train))
    return list(splitter.split(index, train["y"].to_numpy(), train["household_key"].to_numpy()))


def score_pack(y, prob):
    return {
        "auroc": float(roc_auc_score(y, prob)),
        "ap": float(average_precision_score(y, prob)),
        "brier": float(brier_score_loss(y, prob)),
    }


def make_estimator(kind, params, seed):
    if kind == "logistic":
        return LogisticRegression(
            C=params["C"], penalty="l2", solver="lbfgs", max_iter=2000, random_state=seed,
        )
    if kind == "xgboost":
        return XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=seed,
            n_jobs=4,
            **params,
        )
    raise ValueError(kind)


def tune(kind, grid, train, outer_fold):
    """Pick hyperparameters by mean inner-fold AUROC. Do not look at the outer validation fold."""
    y = train["y"].to_numpy()
    rows = []
    for config_id, params in enumerate(grid):
        fold_auroc = []
        fold_brier = []
        for inner_fold, (tr, va) in enumerate(inner_splits(train, outer_fold)):
            prep = FoldPreprocessor(train.attrs["numeric_cols"]).fit(train.iloc[tr])
            model = make_estimator(kind, params, SEED + 1000 + 100 * outer_fold + inner_fold)
            model.fit(prep.transform(train.iloc[tr]), y[tr])
            prob = model.predict_proba(prep.transform(train.iloc[va]))[:, 1]
            fold_auroc.append(roc_auc_score(y[va], prob))
            fold_brier.append(brier_score_loss(y[va], prob))
        rows.append({
            "config_id": config_id,
            "params": params,
            "inner_mean_auroc": float(np.mean(fold_auroc)),
            "inner_mean_brier": float(np.mean(fold_brier)),
        })
    rows.sort(key=lambda row: (-row["inner_mean_auroc"], row["inner_mean_brier"], row["config_id"]))
    return rows[0], rows


def run_spec(cohort, spec):
    """Nested CV for one model. Each person receives one out-of-fold probability."""
    numeric_cols = spec["exposures"] + NUM_COVARIATES
    oof = np.full(len(cohort), np.nan)
    fold_rows = []
    chosen_rows = []
    for outer_fold in range(OUTER_K):
        train = cohort.loc[cohort["outer_fold"].ne(outer_fold)].copy()
        valid = cohort.loc[cohort["outer_fold"].eq(outer_fold)].copy()
        train.attrs["numeric_cols"] = numeric_cols
        chosen, _ = tune(spec["kind"], spec["grid"], train, outer_fold)
        prep = FoldPreprocessor(numeric_cols).fit(train)
        model = make_estimator(spec["kind"], chosen["params"], SEED + 20000 + outer_fold)
        model.fit(prep.transform(train), train["y"].to_numpy())
        train_prob = model.predict_proba(prep.transform(train))[:, 1]
        valid_prob = model.predict_proba(prep.transform(valid))[:, 1]
        oof[valid.index.to_numpy()] = valid_prob
        valid_scores = score_pack(valid["y"], valid_prob)
        train_scores = score_pack(train["y"], train_prob)
        fold_rows.append({
            "model": spec["name"],
            "outer_fold": outer_fold,
            "n_validation": int(len(valid)),
            "events_validation": int(valid["y"].sum()),
            "auroc_validation": valid_scores["auroc"],
            "ap_validation": valid_scores["ap"],
            "brier_validation": valid_scores["brier"],
            "auroc_train_apparent": train_scores["auroc"],
            "brier_train_apparent": train_scores["brier"],
            "config_id": chosen["config_id"],
            "params": json.dumps(chosen["params"]),
            "inner_mean_auroc": chosen["inner_mean_auroc"],
            "inner_mean_brier": chosen["inner_mean_brier"],
        })
        chosen_rows.append({
            "model": spec["name"],
            "outer_fold": outer_fold,
            **chosen["params"],
            "inner_mean_auroc": chosen["inner_mean_auroc"],
            "inner_mean_brier": chosen["inner_mean_brier"],
        })
        print(
            f"{spec['name']} fold {outer_fold}: "
            f"val AUROC {valid_scores['auroc']:.3f}  "
            f"train AUROC {train_scores['auroc']:.3f}  "
            f"params {chosen['params']}",
            flush=True,
        )
    if not np.isfinite(oof).all():
        raise ValueError(f"{spec['name']} has missing out-of-fold predictions.")
    return oof, fold_rows, chosen_rows


def write_report(audit, pooled, fold_metrics):
    lines = [
        "# Member 3 — Logistic regression and XGBoost",
        "",
        "Household-grouped nested cross-validation on Member 2 labels. Outer folds are Member 4's shared folds. "
        "Imputation and tuning use training households only. Models are not class-weighted, so the saved values "
        "are predicted event probabilities.",
        "",
        "## Sample",
        "",
        f"- Participants: **{audit['n']:,}**",
        f"- Households: **{audit['households']:,}**",
        f"- Events: **{audit['events']:,}** ({audit['event_rate'] * 100:.2f}%)",
        f"- BMI values outside {BMI_BOUNDS[0]:.0f}–{BMI_BOUNDS[1]:.0f} set to missing before fold-wise imputation: **{audit['bmi_set_missing']}**",
        "",
        "## Feature sets",
        "",
        f"- 2015 single measurement: `{', '.join(SINGLE_EXPOSURES)}` plus the 2015 covariates.",
        f"- Three-wave repeated measurement: `{', '.join(REPEATED_EXPOSURES)}` plus the same 2015 covariates.",
        "- Numeric missingness uses the training-fold median plus a missing indicator.",
        "- Categorical missingness, including skip-pattern hypertension medication and activity items, is its own category.",
        "- `cog_score_2018` and the age cutoffs are not features.",
        "",
        "## Pooled out-of-fold scores",
        "",
        "These are a sanity check. Member 5 owns the comparison figures and bootstrap intervals.",
        "",
        "| Model | AUROC | Average precision | Brier |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in pooled.itertuples(index=False):
        lines.append(f"| {row.model} | {row.auroc:.3f} | {row.ap:.3f} | {row.brier:.3f} |")
    lines.extend([
        "",
        "## How to read the files",
        "",
        "- `oof_predictions.csv`: one row per person and four probabilities.",
        "- `selected_hyperparameters.csv`: the setting chosen inside each outer training set.",
        "- `fold_metrics.csv`: validation scores and apparent training AUROC for each outer fold.",
        "",
        "A higher training AUROC than validation AUROC is expected. The gap is the overfitting check requested for this member.",
        "",
    ])
    (OUT / "member3_analysis_report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cohort, audit = load_cohort()
    cohort = cohort.reset_index(drop=True)
    print(
        f"Cohort {audit['n']} people, {audit['households']} households, "
        f"{audit['events']} events ({audit['event_rate']:.2%})",
        flush=True,
    )
    specs = [
        {"name": "logit_2015", "kind": "logistic", "grid": LOGIT_GRID, "exposures": SINGLE_EXPOSURES},
        {"name": "logit_repeated", "kind": "logistic", "grid": LOGIT_GRID, "exposures": REPEATED_EXPOSURES},
        {"name": "xgb_2015", "kind": "xgboost", "grid": XGB_GRID, "exposures": SINGLE_EXPOSURES},
        {"name": "xgb_repeated", "kind": "xgboost", "grid": XGB_GRID, "exposures": REPEATED_EXPOSURES},
    ]
    probabilities = {}
    fold_rows = []
    chosen_rows = []
    for spec in specs:
        oof, folds, chosen = run_spec(cohort, spec)
        probabilities[f"p_{spec['name']}"] = oof
        fold_rows.extend(folds)
        chosen_rows.extend(chosen)

    predictions = cohort[
        [
            "participant_id_repaired", "participant_key", "household_key", "hhid", "pn",
            "outer_fold", "incident_cognitive_impairment",
        ]
    ].copy()
    predictions["incident_cognitive_impairment"] = cohort["y"]
    for column, values in probabilities.items():
        predictions[column] = values
    prob_cols = list(probabilities)
    if ((predictions[prob_cols] < 0) | (predictions[prob_cols] > 1)).any().any():
        raise ValueError("Probabilities are outside 0–1.")

    pooled_rows = []
    for column in prob_cols:
        pooled_rows.append({"model": column.removeprefix("p_"), **score_pack(cohort["y"], predictions[column])})
    pooled = pd.DataFrame(pooled_rows)
    fold_metrics = pd.DataFrame(fold_rows)
    chosen_table = pd.DataFrame(chosen_rows)

    predictions.to_csv(OUT / "oof_predictions.csv", index=False)
    fold_metrics.to_csv(OUT / "fold_metrics.csv", index=False)
    chosen_table.to_csv(OUT / "selected_hyperparameters.csv", index=False)
    pooled.to_csv(OUT / "pooled_metrics.csv", index=False)
    summary = {
        "analysis_owner": "Member 3",
        "models": [spec["name"] for spec in specs],
        "sample": audit,
        "outer_fold_source": str(FOLD_PATH.relative_to(ROOT)),
        "seed": SEED,
        "class_weight": None,
        "tuning": "inner 3-fold household AUROC, Brier as tie break",
        "pooled_oof": pooled.to_dict(orient="records"),
    }
    (OUT / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(audit, pooled, fold_metrics)
    print(pooled.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
