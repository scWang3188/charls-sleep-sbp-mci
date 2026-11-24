"""Member 5: evaluate five models on the same held-out CHARLS participants."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score

MEMBER3 = Path("Results/member3")
MEMBER4 = Path("Member4_GRU/CHARLS_Member4_GRU_results")
REFERENCE = MEMBER4 / "shared_outer_folds.csv"
M3_OOF = MEMBER3 / "oof_predictions.csv"
M4_OOF = MEMBER4 / "gru_outer_oof_predictions.csv"
TARGET = "incident_cognitive_impairment"
KEY = "participant_key"
ID_TYPES = {
    key: str for key in (KEY, "household_key", "participant_id_repaired", "hhid", "pn", "label_signature")
}
MODELS = {
    "logit_2015": "Logistic · 2015",
    "logit_repeated": "Logistic · 3 waves",
    "xgb_2015": "XGBoost · 2015",
    "xgb_repeated": "XGBoost · 3 waves",
    "gru": "GRU · 3 waves",
}
METRICS = ("auroc", "ap", "pr_auc_trapezoid", "brier", "sensitivity", "specificity", "f1")
PAIRS = {"Logistic": ("logit_repeated", "logit_2015"), "XGBoost": ("xgb_repeated", "xgb_2015")}
BOOT_SEED = 20301113
N_BOOT = 2000
CHECK_FILES = (
    Path("code/member3_logit_xgboost.py"),
    Path("data/prediction_dataset.csv"),
    MEMBER3 / "selected_hyperparameters.csv",
    REFERENCE,
)


def resolve_root(start=None):
    """Find a checkout from the project root or code/; also accept an explicit root."""
    start = Path.cwd() if start is None else Path(start)
    for folder in (start.resolve(), *start.resolve().parents):
        if (folder / REFERENCE).is_file() and (folder / M3_OOF).is_file():
            return folder
    raise FileNotFoundError(
        "Point REPO_ROOT to the group checkout containing Results/member3 and Member4_GRU."
    )


def content_hash(path):
    """Normalize line endings so equivalent Windows and Unix checkouts match."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n").rstrip(b"\n") + b"\n").hexdigest()


def _read_oof(path):
    data = pd.read_csv(path, dtype=ID_TYPES, float_precision="round_trip")
    identity = [KEY, "household_key", "participant_id_repaired", "hhid", "pn"]
    if (
        data[identity].isna().any().any()
        or data[KEY].duplicated().any()
        or data.participant_id_repaired.duplicated().any()
    ):
        raise ValueError(f"Missing or duplicated participant identity in {path.name}.")
    if not data[TARGET].isin([0, 1]).all() or not data.outer_fold.isin(range(5)).all():
        raise ValueError(f"Unexpected event or outer-fold label in {path.name}.")
    data[TARGET] = data[TARGET].astype(int)
    data["outer_fold"] = data.outer_fold.astype(int)

    def digits(column):
        cleaned = column.str.strip().str.replace(r"\.0+$", "", regex=True)
        if not cleaned.str.fullmatch(r"\d+").all():
            raise ValueError(f"Expected whole-number identifiers in {path.name}.")
        return cleaned.str.lstrip("0").replace("", "0")

    canonical = digits(data.hhid) + ":" + digits(data.pn)
    if not canonical.equals(data[KEY]):
        raise ValueError(f"The composite person key disagrees with hhid/pn in {path.name}.")
    return data.set_index(KEY).sort_index()


def load_predictions(root):
    """Fail on any disagreement before pooling people or comparing models."""
    folds = _read_oof(root / REFERENCE)
    m3 = _read_oof(root / M3_OOF)
    m4 = _read_oof(root / M4_OOF)
    checks = ["household_key", "participant_id_repaired", TARGET, "outer_fold"]
    for name, frame in (("Member 3", m3), ("Member 4", m4)):
        if not frame.index.equals(folds.index):
            raise ValueError(f"{name} and the shared folds have different participant sets.")
        if not frame[checks].equals(folds[checks]):
            raise ValueError(f"{name} disagrees with shared household, ID, event or fold assignments.")
    if folds.label_signature.nunique(dropna=False) != 1 or not folds.label_signature.equals(
        m4.label_signature
    ):
        raise ValueError("The GRU label signature disagrees with the shared fold file.")
    if (
        not m4.incident_ci.equals(m4[TARGET])
        or not m4.analysis_mode.eq("member2_labels").all()
        or not m4.run_profile.eq("full").all()
    ):
        raise ValueError("The GRU input must be the full run using Member 2 outcomes.")
    if (
        set(folds.outer_fold) != set(range(5))
        or folds.groupby("household_key").outer_fold.nunique().max() != 1
    ):
        raise ValueError("Five household-disjoint outer validation folds are required.")
    frame = folds[checks].rename(columns={TARGET: "y"}).copy()
    for model in MODELS:
        frame[model] = m4.prob_gru if model == "gru" else m3["p_" + model]
    scores = frame[list(MODELS)].to_numpy()
    if not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1:
        raise ValueError("All five models must supply finite probabilities in [0, 1] for every person.")
    frame[["ragender", "raeducl", "gru_threshold"]] = m4[["ragender", "raeducl", "threshold"]].to_numpy()
    if not m4.threshold.between(0, 1).all() or m4.groupby("outer_fold").threshold.nunique().ne(1).any():
        raise ValueError("Expected one valid GRU threshold per outer fold.")
    if not np.array_equal((m4.prob_gru >= m4.threshold).astype(int), m4.predicted_class):
        raise ValueError("Stored GRU decisions do not match the probabilities and fold thresholds.")
    return frame, folds.label_signature.iloc[0]


def fold_audit(frame):
    out = (
        frame.groupby("outer_fold")
        .agg(participants=("y", "size"), households=("household_key", "nunique"), events=("y", "sum"))
        .reset_index()
    )
    out["non_events"] = out.participants - out.events
    out["event_rate"] = out.events / out.participants
    return out


def thresholds_for_run(root, frame, rebuild=False):
    from member5_thresholds import MODELS as member3_models
    from member5_thresholds import recover_thresholds

    cache = root / "Results/member5" / "member3_inner_thresholds.csv"
    manifest_path = cache.with_suffix(".json")
    files = {str(p): content_hash(root / p) for p in CHECK_FILES}
    if rebuild or not (cache.is_file() and manifest_path.is_file()):
        recovered = recover_thresholds()
        cache.parent.mkdir(parents=True, exist_ok=True)
        max_differences = {
            metric: float(
                (recovered[f"inner_mean_{metric}"] - recovered[f"archived_inner_{metric}"]).abs().max()
            )
            for metric in ("auroc", "brier")
        }
        # Member 3 saved fitted-model scores, not decision thresholds. Record agreement
        # with its archived inner averages; a new training-only operating rule remains identifiable.
        import sklearn
        import xgboost

        recovered.to_csv(cache, index=False)
        manifest_path.write_text(
            json.dumps(
                {
                    "source_sha256": files,
                    "max_abs_difference": max_differences,
                    "threshold_csv_sha256": content_hash(cache),
                    "sklearn": sklearn.__version__,
                    "xgboost": xgboost.__version__,
                },
                indent=2,
            )
            + "\n"
        )
    else:
        manifest = json.loads(manifest_path.read_text())
        if files != manifest["source_sha256"]:
            raise ValueError(
                "Threshold inputs changed. Rebuild the training-only thresholds for this checkout."
            )
        if content_hash(cache) != manifest["threshold_csv_sha256"]:
            raise ValueError("The threshold table differs from its saved provenance.")
        recovered = pd.read_csv(cache, float_precision="round_trip")
    expected = {(m, f) for m in member3_models for f in range(5)}
    if len(recovered) != len(expected) or set(zip(recovered.model, recovered.outer_fold)) != expected:
        raise ValueError("Each of the four tabular models needs one threshold for each outer fold.")
    if not recovered.threshold.between(0, 1).all():
        raise ValueError("Each decision threshold must be a probability.")
    baselines = recovered[["model", "outer_fold", "threshold"]].assign(source="reconstructed_inner_oof")
    gru = frame.groupby("outer_fold").gru_threshold.first().rename("threshold").reset_index()
    return pd.concat(
        [baselines, gru.assign(model="gru", source="member4_saved_inner_oof")], ignore_index=True
    )


def decisions(frame, thresholds):
    predicted = pd.DataFrame(index=frame.index)
    for model in MODELS:
        per_fold = thresholds.loc[thresholds.model.eq(model)].set_index("outer_fold").threshold
        predicted[model] = frame[model].ge(frame.outer_fold.map(per_fold)).astype(int)
    return predicted


def metrics(y, prob, predicted, weight=None):
    """AP uses stepwise precision. The separately named trapezoidal PR area uses linear interpolation."""
    precision, recall, _ = precision_recall_curve(y, prob, sample_weight=weight)
    tn, fp, fn, tp = np.bincount(2 * y + predicted, weights=weight, minlength=4)
    return np.array(
        [
            roc_auc_score(y, prob, sample_weight=weight),
            -np.sum(np.diff(recall) * precision[:-1]),
            auc(recall, precision),
            np.average((y - prob) ** 2, weights=weight),
            tp / (tp + fn),
            tn / (tn + fp),
            2 * tp / (2 * tp + fp + fn),
        ]
    )


def performance(frame, predicted):
    rows = []
    for model in MODELS:
        y = frame.y.to_numpy(dtype=int)
        prob, label = frame[model].to_numpy(), predicted.loc[frame.index, model].to_numpy()
        tn, fp, fn, tp = np.bincount(2 * y + label, minlength=4)
        row = dict(zip(METRICS, metrics(y, prob, label)))
        rows.append(
            dict(
                model=model,
                participants=len(y),
                events=int(y.sum()),
                tn=tn,
                fp=fp,
                fn=fn,
                tp=tp,
                mean_predicted_risk=prob.mean(),
                **row,
            )
        )
    return pd.DataFrame(rows)


def bootstrap(frame, predicted, n_boot=N_BOOT, seed=BOOT_SEED):
    """Draw whole households with replacement and apply each draw to every fixed model."""
    households, code = np.unique(frame.household_key.to_numpy(), return_inverse=True)
    y = frame.y.to_numpy(dtype=int)
    models = list(MODELS)
    inputs = [(frame[m].to_numpy(), predicted[m].to_numpy()) for m in models]
    draws = np.empty((n_boot, len(models), len(METRICS)))
    rng = np.random.default_rng(seed)
    for i in range(n_boot):
        picked = rng.integers(len(households), size=len(households))
        weight = np.bincount(picked, minlength=len(households))[code]
        if len(np.unique(y[weight > 0])) < 2:
            raise ValueError("A sampled cohort has only one outcome class.")
        for j, (prob, label) in enumerate(inputs):
            draws[i, j] = metrics(y, prob, label, weight)
    point = np.stack([metrics(y, prob, label) for prob, label in inputs])

    def intervals(name, estimate, values):
        low, high = np.quantile(values, [0.025, 0.975], axis=0)
        return [
            {
                "series": name,
                "metric": metric,
                "estimate": estimate[k],
                "ci_low": low[k],
                "ci_high": high[k],
            }
            for k, metric in enumerate(METRICS)
        ]

    absolute, paired = [], []
    for j, model in enumerate(models):
        absolute.extend(intervals(model, point[j], draws[:, j]))
    for family, (new, old) in PAIRS.items():
        a, b = models.index(new), models.index(old)
        paired.extend(intervals(family, point[a] - point[b], draws[:, a] - draws[:, b]))
    return pd.DataFrame(absolute).rename(columns={"series": "model"}), pd.DataFrame(paired).rename(
        columns={"series": "family"}
    )


def training_validation(root, per_fold):
    """Compare apparent training and held-out AUROC, with equal weight for each fold."""
    tabular = pd.read_csv(root / MEMBER3 / "fold_metrics.csv")
    gru = pd.read_csv(root / MEMBER4 / "fold_results.csv").assign(model="gru")
    keys = ["model", "outer_fold"]
    columns = keys + ["n_validation", "events_validation", "auroc_train_apparent", "auroc_validation"]
    archived = pd.concat([tabular[columns], gru[columns]], ignore_index=True)
    check = per_fold[keys + ["participants", "events", "auroc"]].merge(
        archived, on=keys, how="outer", validate="one_to_one", indicator=True
    )
    if (
        not check["_merge"].eq("both").all()
        or not check.n_validation.eq(check.participants).all()
        or not check.events_validation.eq(check.events).all()
        or not np.allclose(check.auroc_validation, check.auroc, atol=1e-8, rtol=0)
        or not check.auroc_train_apparent.between(0, 1).all()
    ):
        raise ValueError("Training and validation records do not match the five-model fold results.")

    summary = archived.groupby("model").agg(
        folds=("outer_fold", "nunique"),
        mean_train_auroc=("auroc_train_apparent", "mean"),
        mean_validation_auroc=("auroc_validation", "mean"),
    ).loc[list(MODELS)]
    summary["train_minus_validation"] = summary.mean_train_auroc - summary.mean_validation_auroc
    return summary.reset_index()


def calibration_bins(frame):
    """Each model forms its own risk deciles; participants with tied scores stay together."""
    parts = []
    for model in MODELS:
        risk = frame[model]
        edges = np.unique(np.quantile(risk, np.linspace(0, 1, 11)))
        bins = np.searchsorted(edges[1:-1], risk, side="left") + 1
        grouped = frame.assign(decile=bins).groupby("decile")
        part = grouped.agg(
            participants=("y", "size"),
            events=("y", "sum"),
            predicted=(model, "mean"),
            observed=("y", "mean"),
            min_risk=(model, "min"),
            max_risk=(model, "max"),
        ).reset_index()
        parts.append(part.assign(model=model))
    return pd.concat(parts, ignore_index=True)


def subgroup_performance(frame, predicted):
    """Descriptive checks, suppress estimates with fewer than 10 events or 10 non-events."""
    rows = []
    for variable in ("ragender", "raeducl"):
        for level, group in frame.groupby(variable, dropna=False):
            events = int(group.y.sum())
            supported = min(events, len(group) - events) >= 10
            if supported:
                part = performance(group, predicted)[["model", *METRICS]]
            else:
                part = pd.DataFrame({"model": list(MODELS)}).reindex(columns=["model", *METRICS])
            rows.append(
                part.assign(
                    variable=variable,
                    level=level,
                    participants=len(group),
                    events=events,
                    non_events=len(group) - events,
                    estimable=supported,
                )
            )
    return pd.concat(rows, ignore_index=True)


def fixed_threshold_analysis(frame):
    """Sensitivity of the operating characteristics to three common probability cutoffs."""
    rows = []
    for cutoff in (0.10, 0.15, 0.20):
        result = performance(frame, frame[list(MODELS)].ge(cutoff).astype(int))
        keep = ["model", "tn", "fp", "fn", "tp", "sensitivity", "specificity", "f1"]
        rows.append(result[keep].assign(threshold=cutoff))
    return pd.concat(rows, ignore_index=True)


def run(root, *, n_boot=N_BOOT, seed=BOOT_SEED, rebuild_thresholds=False):
    """Write aggregate evaluation outputs. Run from the checkout root or code/."""
    from member5_figures import plot_curves

    root = resolve_root(root)
    out = root / "Results/member5"
    out.mkdir(parents=True, exist_ok=True)
    frame, signature = load_predictions(root)
    thresholds = thresholds_for_run(root, frame, rebuild_thresholds)
    predicted = decisions(frame, thresholds)
    folds = fold_audit(frame)
    pooled = performance(frame, predicted)
    per_fold = pd.concat(
        [
            performance(rows, predicted).assign(outer_fold=fold)
            for fold, rows in frame.groupby("outer_fold")
        ],
        ignore_index=True,
    )
    training = training_validation(root, per_fold)
    calibration = calibration_bins(frame)
    absolute, paired = bootstrap(frame, predicted, n_boot, seed)
    tables = {
        "fold_audit": folds,
        "fold_performance": per_fold,
        "training_validation": training,
        "pooled_performance": pooled,
        "performance_intervals": absolute,
        "paired_differences": paired,
        "operating_thresholds": thresholds,
        "calibration_deciles": calibration,
        "subgroup_performance": subgroup_performance(frame, predicted),
        "fixed_threshold_sensitivity": fixed_threshold_analysis(frame),
    }
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    plot_curves(frame, calibration, out)
    summary = {
        "participants": len(frame),
        "households": int(frame.household_key.nunique()),
        "events": int(frame.y.sum()),
        "prevalence": float(frame.y.mean()),
        "outer_folds": len(folds),
        "participant_alignment": "exact (both identifiers, household, outcome and fold)",
        "households_spanning_multiple_folds": int(
            (frame.groupby("household_key").outer_fold.nunique() > 1).sum()
        ),
        "oof_predictions_per_person_per_model": 1,
        "label_signature": signature,
        "bootstrap_draws": n_boot,
        "bootstrap_seed": seed,
        "bootstrap_unit": "household",
        "confidence_interval": "percentile 95%",
        "fitted_probabilities_and_thresholds_held_fixed": True,
        "paired_contrast": "three waves minus 2015",
        "primary_metric": "auroc",
        "primary_pr_summary": "average precision (AP)",
        "source_sha256": {
            str(p): content_hash(root / p)
            for p in (M3_OOF, M4_OOF, REFERENCE, MEMBER3 / "fold_metrics.csv", MEMBER4 / "fold_results.csv")
        },
    }
    (out / "evaluation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return tables, summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--rebuild-thresholds", action="store_true")
    args = parser.parse_args()
    tables, summary = run(args.repo_root, rebuild_thresholds=args.rebuild_thresholds)
    print(
        tables["pooled_performance"][
            ["model", "auroc", "ap", "brier", "sensitivity", "specificity", "f1"]
        ]
        .round(4)
        .to_string(index=False)
    )
