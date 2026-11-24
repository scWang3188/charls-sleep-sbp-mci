"""Compare people included in the prediction cohort with those excluded at each step."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WAVE_DIRS = {
    2011: "household_and_community_questionnaire_data",
    2013: "CHARLS2013_Dataset",
    2015: "CHARLS2015r",
}
SLEEP = [f"sleep{year}" for year in WAVE_DIRS]
SBP = ["r1systo", "r2systo", "r3systo"]
COGNITION = ["r3orient", "r3ser7", "r4orient", "r4ser7"]
PERSON = ["hhid", "pn"]
OUTCOME = "incident_cognitive_impairment"
STAGES = [
    "All Harmonized CHARLS respondents",
    "Interviewed in 2011 at age 45 or older",
    "Sleep reported in all three waves",
    "SBP measured in all three waves",
    "Cognition recorded in 2015 and 2018",
    "Outside the reference households",
    "Eligible for prediction",
]
REASONS = [
    "No 2011 interview, age under 45 or age missing",
    "Missing sleep in one or more waves",
    "Missing SBP in one or more waves",
    "Missing cognition in 2015 or 2018",
    "Reference household",
    "Impaired at baseline",
]
INCLUDED = "Included in prediction"
EXCLUDED = "All excluded after study entry"
MEASURES = {
    "r1agey": "Age in 2011 (years)",
    "r3agey": "Age in 2015 (years)",
    "sleep2015": "Nightly sleep in 2015 (hours)",
    "r3systo": "Systolic blood pressure in 2015 (mmHg)",
    "cog_score_2015": "Cognitive score in 2015 (0–9)",
}
CATEGORIES = {
    "ragender": ("Sex", {1: "Men", 2: "Women"}),
    "raeducl": (
        "Education",
        {
            0: "No schooling (code 0)",
            1: "Less than lower secondary",
            2: "Upper secondary or vocational",
            3: "Tertiary",
        },
    ),
}


def survey_paths(raw_dir, sleep_2011=None):
    """Locate the Harmonized file and the three wave files in their release folders."""
    raw_dir = Path(raw_dir).expanduser()
    paths = {}
    for year, folder in WAVE_DIRS.items():
        if year == 2011 and sleep_2011:
            path = Path(sleep_2011).expanduser()
        else:
            directory = raw_dir / folder
            matches = [
                p
                for p in directory.glob("*")
                if p.name.casefold() == "health_status_and_functioning.dta"
            ]
            if len(matches) != 1:
                raise FileNotFoundError(
                    f"Expected one health_status_and_functioning.dta in {directory}."
                )
            path = matches[0]
        if not path.is_file():
            raise FileNotFoundError(path)
        paths[year] = path
    return raw_dir / "H_CHARLS_D_Data.dta", paths


def merge_sleep_history(harmonized, wave_files):
    """Match reported sleep to the Harmonized person ID, including the 2011 ID format."""
    merged = harmonized.copy()
    merged["ID"] = merged.ID.astype(str)
    for year, path in wave_files.items():
        wave = pd.read_stata(path, columns=["ID", "da049"], convert_categoricals=False)
        person_id = wave.ID.astype(str)
        if year == 2011:
            person_id = person_id.str[:9] + "0" + person_id.str[9:]
        wave["ID"] = person_id
        wave = wave.rename(columns={"da049": f"sleep{year}"})
        merged = merged.merge(wave, on="ID", how="left", validate="one_to_one")
    return merged


def screening_masks(data):
    """Apply Member 1's successive entry, sleep, blood-pressure and cognition screens."""
    entry = data.inw1.eq(1) & data.r1agey.ge(45)
    sleep = entry & data[SLEEP].notna().all(axis=1)
    sbp = sleep & data[SBP].notna().all(axis=1)
    cognition = sbp & data[COGNITION].notna().all(axis=1)
    return entry, sleep, sbp, cognition


def index_people(data):
    data = data.copy()
    ids = data[PERSON].apply(pd.to_numeric, errors="raise")
    if ids.isna().any().any() or ids.mod(1).ne(0).any().any():
        raise ValueError("A household ID or person number is missing or non-integral.")
    data[PERSON] = ids.astype("int64")
    return data.set_index(PERSON, verify_integrity=True).sort_index()


def classify_participants(raw, status, modeled):
    """Apply one exclusion reason per person and verify the link to the modeling data."""
    data, status, modeled = (index_people(x) for x in (raw, status, modeled))
    entry, sleep, sbp, cognition = screening_masks(data)
    if not data.index[cognition].equals(status.index):
        raise ValueError("Raw three-wave candidates do not match Member 2's candidate file.")

    reference = status.in_reference_household
    impaired = status.baseline_impaired
    eligible = status.eligible_prediction
    if (
        status[["in_reference_household", "baseline_impaired", "eligible_prediction"]]
        .isna()
        .any()
        .any()
    ):
        raise ValueError("Missing eligibility flags in Member 2's candidate file.")
    if not eligible.eq(~reference & ~impaired).all():
        raise ValueError("Inconsistent reference-household or baseline-impairment flags.")
    outcomes = status.loc[eligible, OUTCOME]
    if not outcomes.index.equals(modeled.index) or not outcomes.isin([0, 1]).all():
        raise ValueError("Eligible participants or event codes differ from the modeling cohort.")
    if not np.array_equal(outcomes.to_numpy(), modeled[OUTCOME].to_numpy()):
        raise ValueError("Incident outcomes differ from the modeling cohort.")

    group = pd.Series(INCLUDED, index=data.index, name="group")
    group.loc[~entry] = REASONS[0]
    group.loc[entry & ~sleep] = REASONS[1]
    group.loc[sleep & ~sbp] = REASONS[2]
    group.loc[sbp & ~cognition] = REASONS[3]
    group.loc[status.index[reference]] = REASONS[4]
    group.loc[status.index[~reference & impaired]] = REASONS[5]
    data["group"] = group
    data["cog_score_2015"] = data.r3orient + data.r3ser7
    excluded = group.value_counts().reindex(REASONS, fill_value=0).to_numpy()
    remaining = len(data) - np.cumsum([0, *excluded])
    if remaining[-1] != len(modeled):
        raise ValueError("The final flowchart count differs from the modeling cohort.")
    flow = pd.DataFrame(
        {
            "stage": STAGES,
            "remaining_n": remaining,
            "excluded_this_step": [0, *excluded],
            "reason": ["", *REASONS],
        }
    )
    return data.loc[entry], flow


def compare_characteristics(entrants):
    """Keep observed and missing denominators for every estimate and selection group."""
    groups = {INCLUDED: entrants.group.eq(INCLUDED), EXCLUDED: entrants.group.ne(INCLUDED)}
    groups.update({reason: entrants.group.eq(reason) for reason in REASONS[1:]})
    for column, (_, levels) in CATEGORIES.items():
        if not entrants[column].dropna().isin(levels).all():
            raise ValueError(f"Unknown CHARLS code in {column}.")
    rows = []
    for name, mask in groups.items():
        group = entrants.loc[mask]
        for column, label in MEASURES.items():
            values = group[column].dropna()
            rows.append(
                (
                    name,
                    len(group),
                    label,
                    "",
                    len(values),
                    group[column].isna().sum(),
                    values.mean(),
                    values.std(),
                    np.nan,
                    np.nan,
                )
            )
        for column, (label, levels) in CATEGORIES.items():
            values = group[column].dropna()
            for code, level in levels.items():
                if code == 0 and not entrants[column].eq(0).any():
                    continue
                count = values.eq(code).sum()
                percent = 100 * count / len(values) if len(values) else np.nan
                rows.append(
                    (
                        name,
                        len(group),
                        label,
                        level,
                        len(values),
                        group[column].isna().sum(),
                        np.nan,
                        np.nan,
                        count,
                        percent,
                    )
                )
    return pd.DataFrame(
        rows,
        columns=[
            "group",
            "group_n",
            "characteristic",
            "level",
            "observed_n",
            "missing_n",
            "mean",
            "sd",
            "n",
            "percent",
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=os.environ.get("CHARLS_DATA_DIR"),
        help="Directory containing Harmonized CHARLS D and the survey wave folders.",
    )
    parser.add_argument(
        "--sleep-2011",
        type=Path,
        default=os.environ.get("CHARLS_SLEEP_2011"),
        help="The extracted 2011 health file if stored outside the default folder.",
    )
    parser.add_argument(
        "--candidate-status",
        type=Path,
        required=True,
        help="all_candidates_with_outcome_status.csv from the Member 2 notebook.",
    )
    args = parser.parse_args()
    if args.raw_dir is None:
        parser.error("Set CHARLS_DATA_DIR or supply --raw-dir.")
    harm, waves = survey_paths(args.raw_dir, args.sleep_2011)
    columns = ["ID", *PERSON, "inw1", "r1agey", "r3agey", "ragender", "raeducl", *SBP, *COGNITION]
    raw = merge_sleep_history(pd.read_stata(harm, columns=columns, convert_categoricals=False), waves)
    flags = ["in_reference_household", "baseline_impaired", "eligible_prediction"]
    status = pd.read_csv(
        args.candidate_status, usecols=[*PERSON, *flags, OUTCOME], dtype=dict.fromkeys(flags, "boolean")
    )
    modeled = pd.read_csv(ROOT / "data/prediction_dataset.csv", usecols=[*PERSON, OUTCOME])
    entrants, flow = classify_participants(raw, status, modeled)
    table = compare_characteristics(entrants)
    output = ROOT / "Results"
    events = int(modeled[OUTCOME].sum())
    from cohort_figures import plot_flow, write_comparison_report

    output.mkdir(exist_ok=True)
    flow.to_csv(output / "cohort_flow.csv", index=False)
    table.to_csv(output / "cohort_characteristics.csv", index=False, float_format="%.8g")
    plot_flow(flow, modeled.hhid.nunique(), events, output / "Figure1 participant_flowchart.png")
    write_comparison_report(table, flow, events, output / "cohort_comparison.md")
    print(flow[["stage", "remaining_n", "excluded_this_step"]].to_string(index=False))


if __name__ == "__main__":
    main()
