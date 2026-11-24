"""Render the cohort flow and the descriptive comparison from aggregate counts."""

import textwrap

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch


def plot_flow(flow, households, events, filename):
    ink, muted, teal = "#183444", "#496273", "#096B67"
    fig, ax = plt.subplots(figsize=(10, 8.6))
    fig.subplots_adjust(left=0, bottom=0, right=1, top=1)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    def box(x, y, width, height, face, edge):
        ax.add_patch(
            FancyBboxPatch(
                (x, y - height / 2),
                width,
                height,
                boxstyle="round,pad=0.004,rounding_size=0.009",
                facecolor=face,
                edgecolor=edge,
                linewidth=0.9,
            )
        )

    def arrow(start, end):
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops={
                "arrowstyle": "-|>",
                "color": "#79909B",
                "lw": 1.0,
                "shrinkA": 0,
                "shrinkB": 0,
                "mutation_scale": 10,
            },
        )

    ax.text(0.05, 0.952, "Who entered the prediction cohort?", size=22, color=ink, weight="bold")
    ax.text(
        0.05,
        0.916,
        "CHARLS · Sleep and systolic blood pressure in 2011, 2013 and 2015",
        size=11,
        color=muted,
    )
    ax.text(0.05, 0.855, "People remaining", size=11, weight="bold", color=teal)
    ax.text(0.59, 0.855, "Excluded at this step", size=11, weight="bold", color=muted)

    centers = [0.793 - 0.099 * i for i in range(len(flow))]
    for i, row in enumerate(flow.itertuples(index=False)):
        y = centers[i]
        last = i == len(flow) - 1
        box(0.05, y, 0.478, 0.063, "#DFF1ED" if last else "#F1F6F8", teal if last else "#C6D6DE")
        ax.text(
            0.068,
            y,
            f"{row.remaining_n:,}",
            va="center",
            size=14.5,
            weight="bold",
            color=teal if last else ink,
        )
        ax.text(0.177, y, textwrap.fill(row.stage, 33), va="center", size=10.5, color=ink)
        if i:
            middle = (centers[i - 1] + y) / 2
            arrow((0.27, centers[i - 1] - 0.036), (0.27, y + 0.037))
            arrow((0.27, middle), (0.576, middle))
            ax.text(
                0.59,
                middle,
                f"{row.excluded_this_step:,}",
                va="center",
                size=12,
                weight="bold",
                color=ink,
            )
            ax.text(0.668, middle, textwrap.fill(row.reason, 32), va="center", size=10, color=muted)

    total = flow.remaining_n.iloc[-1]
    ax.text(
        0.055,
        0.128,
        f"Follow-up in 2018  ·  {total:,} people from {households:,} households",
        size=11,
        weight="bold",
        color=ink,
    )
    ax.text(
        0.055,
        0.088,
        f"{events:,} met the study definition of impairment ({events / total:.1%})",
        size=11.5,
        weight="bold",
        color=teal,
    )
    ax.text(
        0.055,
        0.054,
        f"{total - events:,} did not meet the definition ({1 - events / total:.1%})",
        size=10.5,
        color=muted,
    )
    fig.savefig(filename, dpi=200, facecolor="white", metadata={"Software": "Matplotlib"})
    plt.close(fig)


def write_comparison_report(table, flow, events, filename):
    groups = list(table["group"].drop_duplicates())
    included, excluded = groups[:2]
    groupsizes = table.groupby("group").group_n.first()
    first = table.loc[table.group.eq(included)].set_index(["characteristic", "level"])
    second = table.loc[table.group.eq(excluded)].set_index(["characteristic", "level"])

    def estimate(row):
        if pd.isna(row.n):
            return f"{row['mean']:.1f} ({row.sd:.1f})" if row.observed_n else "—"
        return f"{int(row.n):,} ({row.percent:.1f}%)" if row.observed_n else "—"

    lines = [
        "# Who was included in the study?",
        "",
        (
            f"Of the {flow.remaining_n.iloc[1]:,} people interviewed in 2011 at age 45 or older, "
            f"{groupsizes[included]:,} entered the prediction cohort and {groupsizes[excluded]:,} "
            f"were excluded. At study entry, those included averaged "
            f"{first.loc[('Age in 2011 (years)', ''), 'mean']:.1f} years of age, compared with "
            f"{second.loc[('Age in 2011 (years)', ''), 'mean']:.1f} among those excluded. "
            f"Women made up {first.loc[('Sex', 'Women'), 'percent']:.1f}% of those included and "
            f"{second.loc[('Sex', 'Women'), 'percent']:.1f}% of those excluded."
        ),
        "",
        "## Participant characteristics",
        "",
        (
            "Continuous measures are shown as mean (SD). Counts and percentages describe sex and "
            "education. Each estimate uses the people with an observed value in that group. "
            "Age in 2011 refers to study entry. The 2015 measurements describe the prediction baseline."
        ),
        "",
        "| Characteristic | Included | Observed n | Excluded | Observed n |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, row in first.iterrows():
        other = second.loc[key]
        label = key[0] if not key[1] else f"{key[0]} · {key[1]}"
        lines.append(
            f"| {label} | {estimate(row)} | {row.observed_n:,} | "
            f"{estimate(other)} | {other.observed_n:,} |"
        )
    lines += [
        "",
        "## Why people were excluded",
        "",
        (
            "Each person appears under the first criterion they did not meet. The reference households "
            "were set aside to define the cognitive score cutoffs. Participants with baseline "
            "impairment were excluded so that the study could identify new cases."
        ),
        "",
        (
            "| First reason for exclusion | People | Mean age in 2011 | Women | "
            "Mean 2015 cognitive score | People with a 2015 score |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for group in groups[2:]:
        row = table.loc[table.group.eq(group)].set_index(["characteristic", "level"])
        age = row.loc[("Age in 2011 (years)", "")]
        women = row.loc[("Sex", "Women")]
        score = row.loc[("Cognitive score in 2015 (0–9)", "")]
        lines.append(
            f"| {group} | {groupsizes[group]:,} | {age['mean']:.1f} | "
            f"{women.percent:.1f}% | {score['mean']:.1f} | {score.observed_n:,} |"
        )
    score = second.loc[("Cognitive score in 2015 (0–9)", "")]
    lines += [
        "",
        (
            f"Only {score.observed_n:,} of the {groupsizes[excluded]:,} excluded people had a "
            "2015 cognitive score. The overall comparison combines missing measurements, the "
            "reference-household holdout and baseline impairment. It cannot isolate the effect "
            "of loss to follow-up."
        ),
        "",
        (
            f"The {flow.excluded_this_step.iloc[1]:,} people outside the 2011 entry criteria appear "
            "in the flowchart. The characteristics comparison starts with those who met those criteria. "
            f"Among the final {groupsizes[included]:,}, {events:,} met the outcome definition in 2018."
        ),
        "",
        (
            "[Participant flowchart](Figure1%20participant_flowchart.png) · "
            "[Counts at every step](cohort_flow.csv) · "
            "[All estimates and missing-value counts by reason](cohort_characteristics.csv)"
        ),
    ]
    filename.write_text("\n".join(lines) + "\n", encoding="utf-8")
