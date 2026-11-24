"""ROC, precision–recall and calibration from the common outer-fold predictions."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from member5_evaluation import MODELS
from sklearn.metrics import precision_recall_curve, roc_curve

STYLES = {
    "logit_2015": ("#29928A", (0, (4, 2))),
    "logit_repeated": ("#075B59", "-"),
    "xgb_2015": ("#CA8239", (0, (4, 2))),
    "xgb_repeated": ("#904417", "-"),
    "gru": ("#705192", (0, (5, 1.6, 1.2, 1.6))),
}


def plot_curves(frame, calibration, output):
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "axes.labelcolor": "#334850",
            "xtick.color": "#435761",
            "ytick.color": "#435761",
        }
    ):
        fig, axes = plt.subplots(1, 3, figsize=(13.35, 5.05))
        fig.subplots_adjust(left=0.067, right=0.986, bottom=0.25, top=0.79, wspace=0.37)
        titles = ("A   ROC", "B   Precision–recall", "C   Calibration")
        labels = (
            ("False positive rate", "True positive rate"),
            ("Recall", "Precision"),
            ("Mean predicted risk", "Observed event rate"),
        )
        for axis, title, (xlabel, ylabel) in zip(axes, titles, labels):
            axis.set_title(title, loc="left", fontsize=14, color="#163537", fontweight="semibold", pad=12)
            axis.set(xlabel=xlabel, ylabel=ylabel)
            axis.grid(True, color="#DFE6E5", linewidth=0.65)
            axis.set_axisbelow(True)
            for side in ("left", "bottom"):
                axis.spines[side].set_color("#A4B4B1")
            axis.tick_params(length=3, width=0.6)
        reference = {"color": "#84918E", "ls": (0, (2.4, 2.4)), "lw": 1.3, "zorder": 1}
        axes[0].plot([0, 1], [0, 1], **reference)
        axes[1].axhline(frame.y.mean(), **reference)
        max_bin = calibration[["predicted", "observed"]].max().max()
        upper = max(0.3, np.ceil((max_bin + 0.02) * 10) / 10)
        axes[2].plot([0, upper], [0, upper], **reference)
        for model, (color, linestyle) in STYLES.items():
            fpr, tpr, _ = roc_curve(frame.y, frame[model])
            precision, recall, _ = precision_recall_curve(frame.y, frame[model])
            kwargs = {"color": color, "ls": linestyle, "lw": 1.4, "alpha": 0.92}
            axes[0].plot(fpr, tpr, **kwargs)
            axes[1].step(recall[::-1], precision[::-1], where="pre", **kwargs)
            bins = calibration.loc[calibration.model.eq(model)]
            axes[2].plot(bins.predicted, bins.observed, marker="o", ms=3.8, **kwargs)
        for axis in axes[:2]:
            axis.set(
                xlim=(0, 1), ylim=(0, 1.015), xticks=np.linspace(0, 1, 6), yticks=np.linspace(0, 1, 6)
            )
        axes[1].annotate(
            f"Event rate {frame.y.mean():.1%}",
            (0.96, frame.y.mean()),
            xytext=(0, -7),
            textcoords="offset points",
            ha="right",
            va="top",
            fontsize=8.4,
            color="#526461",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
        )
        axes[2].set(xlim=(0, upper), ylim=(0, upper))
        for axis in axes:
            axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axes[2].set_aspect("equal", adjustable="box")
        handles = [
            Line2D([0], [0], color=c, ls=ls, lw=2.2, label=MODELS[m]) for m, (c, ls) in STYLES.items()
        ]
        fig.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.07),
            ncol=5,
            frameon=False,
            fontsize=10,
            handlelength=3,
            columnspacing=2.25,
        )
        fig.text(
            0.067,
            0.956,
            "How well did the models predict new cognitive impairment by 2018?",
            color="#173839",
            fontsize=18,
            weight="semibold",
            ha="left",
            va="top",
        )
        fig.text(
            0.067,
            0.893,
            f"{len(frame):,} participants  •  {int(frame.y.sum()):,} events  •  pooled predictions from five household-held-out folds",
            color="#536967",
            fontsize=10.4,
            ha="left",
            va="top",
        )
        fig.text(
            0.067,
            0.034,
            "Reference lines show chance ranking (A), the cohort event rate (B), and exact calibration (C). Each calibration point represents one model-specific risk decile.",
            ha="left",
            fontsize=9,
            color="#526461",
        )
        fig.savefig(output / "model_evaluation.png", dpi=210, facecolor="white")
        fig.savefig(output / "model_evaluation.pdf", facecolor="white")
        plt.close(fig)
