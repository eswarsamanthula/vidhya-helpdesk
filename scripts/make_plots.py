from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from helpdesk.config import METRICS_PATH, REPORTS_DIR

FIG_DIR = REPORTS_DIR / "figures"
GREEN = "#2f5d50"
SAGE = "#7fa694"
AMBER = "#c58a3d"
RUST = "#a94a3d"
INK = "#1f2933"


def style_axis(ax, title, ylabel=None):
    ax.set_title(title, fontsize=12, color=INK, pad=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(colors=INK, labelsize=9)
    ax.grid(axis="y", color="#e1e5e1", linewidth=0.8)
    ax.set_axisbelow(True)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.dpi": 150})

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    detail = pd.read_csv(REPORTS_DIR / "evaluation_results.csv")
    comparison = pd.read_csv(REPORTS_DIR / "config_comparison.csv")

    labels = [
        ("Overall\naccuracy", metrics["overall_accuracy"]),
        ("Top-1\nretrieval", metrics["top1_supported_accuracy"]),
        ("Top-3\nretrieval", metrics["top3_supported_accuracy"]),
        ("Category\naccuracy", metrics["category_accuracy"]),
        ("Unsupported\ndetection", metrics["unsupported_detection_rate"]),
        ("False\nacceptance", metrics["false_acceptance_rate"]),
    ]
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    names = [x[0] for x in labels]
    values = [x[1] for x in labels]
    colors = [GREEN, SAGE, SAGE, GREEN, GREEN, RUST]
    bars = ax.bar(names, values, color=colors, width=0.62)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.1%}",
                ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_ylim(0, 1.08)
    style_axis(ax, f"Final test performance ({metrics['total_queries']} queries)", "Rate")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "metrics_overview.png", bbox_inches="tight")
    plt.close(fig)

    per_type = metrics["per_query_type"]
    order = ["direct", "paraphrase", "spelling", "ambiguous", "out_of_scope"]
    order = [k for k in order if k in per_type]
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    vals = [per_type[k]["accuracy"] for k in order]
    bars = ax.bar([k.replace("_", " ").title() for k in order], vals, color=SAGE, width=0.6)
    for bar, value in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.1%}",
                ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_ylim(0, 1.08)
    style_axis(ax, "Decision accuracy by query type", "Accuracy")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "accuracy_by_query_type.png", bbox_inches="tight")
    plt.close(fig)

    per_cat = metrics["per_category"]
    cats = list(per_cat.keys())
    top1 = [per_cat[c]["top1_accuracy"] for c in cats]
    answered = [per_cat[c]["answered_accuracy"] for c in cats]
    x = np.arange(len(cats))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    ax.bar(x - width / 2, top1, width, label="Top-1 retrieval", color=GREEN)
    ax.bar(x + width / 2, answered, width, label="Top-1 after threshold", color=SAGE)
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace(" ", "\n") for c in cats], fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    style_axis(ax, "Category-wise retrieval performance", "Accuracy")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "category_accuracy.png", bbox_inches="tight")
    plt.close(fig)

    supported = detail[~detail["expect_fallback"]]["score"]
    unsupported = detail[detail["expect_fallback"]]["score"]
    fig, ax = plt.subplots(figsize=(7.8, 4.0))
    bins = np.linspace(0, 1, 21)
    ax.hist(supported, bins=bins, alpha=0.72, color=SAGE, label="Supported queries")
    ax.hist(unsupported, bins=bins, alpha=0.72, color=RUST, label="Out-of-scope queries")
    ax.axvline(metrics["threshold"], color=INK, linestyle="--", linewidth=1.2,
               label=f"Threshold = {metrics['threshold']:.2f}")
    ax.legend(frameon=False, fontsize=9)
    style_axis(ax, "Best-match cosine similarity by query class", "Number of queries")
    ax.set_xlabel("Cosine similarity score", color=INK)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "similarity_distribution.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.0, 4.1))
    focus = comparison[
        (comparison["config_name"] == metrics["config_name"])
        & (comparison["spell_correct"] == bool(metrics["spell_correct"]))
    ].sort_values("threshold")
    ax.plot(focus["threshold"], focus["balanced_score"], marker="o", color=GREEN,
            label="Balanced score")
    ax.plot(focus["threshold"], focus["overall_accuracy"], marker="s", color=SAGE,
            label="Overall accuracy")
    ax.axvline(metrics["threshold"], color=RUST, linestyle="--", linewidth=1.1,
               label=f"Selected threshold = {metrics['threshold']:.2f}")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Similarity threshold", color=INK)
    ax.legend(frameon=False, fontsize=9)
    style_axis(ax, f"Threshold calibration - {metrics['config_name']}", "Score")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "threshold_calibration.png", bbox_inches="tight")
    plt.close(fig)

    best_per_combo = (
        comparison.sort_values("balanced_score", ascending=False)
        .groupby(["config_name", "spell_correct"], as_index=False)
        .first()
    )
    best_per_combo["label"] = (
        best_per_combo["config_name"]
        + np.where(best_per_combo["spell_correct"], "\n+ spelling", "\nno spelling")
    )
    best_per_combo = best_per_combo.sort_values("balanced_score")
    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    bars = ax.barh(best_per_combo["label"], best_per_combo["balanced_score"], color=SAGE)
    for bar, value in zip(bars, best_per_combo["balanced_score"]):
        ax.text(value + 0.005, bar.get_y() + bar.get_height() / 2, f"{value:.3f}",
                va="center", fontsize=9, color=INK)
    ax.set_xlim(0, 1.05)
    style_axis(ax, "Best calibration score by retrieval configuration", "Balanced score")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "config_comparison.png", bbox_inches="tight")
    plt.close(fig)

    counts = metrics["decision_counts"]
    matrix = np.array([
        [counts["supported_answered"], counts["supported_rejected"]],
        [counts["unsupported_accepted"], counts["unsupported_rejected"]],
    ])
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    im = ax.imshow(matrix, cmap="Greens", aspect="auto")
    ax.set_xticks([0, 1], labels=["Answered", "Rejected"])
    ax.set_yticks([0, 1], labels=["Supported", "Out-of-scope"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    fontsize=13, color="#10241d")
    ax.set_title("Decision matrix on final test", fontsize=12, color=INK)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "decision_matrix.png", bbox_inches="tight")
    plt.close(fig)

    print(f"Wrote {len(list(FIG_DIR.glob('*.png')))} figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
