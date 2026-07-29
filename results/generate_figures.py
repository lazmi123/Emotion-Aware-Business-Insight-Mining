"""Generate the static result figures used in the README, docs, and paper.

Every figure is produced from the aggregate CSVs in results/tables/, which
in turn mirror the tables reported in Chapter 4 of the thesis. No raw review
data is used or required to run this script.

Run with:
    python results/generate_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "tables"
FIGURES = ROOT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

PALETTE = {
    "positive": "#2E7D32",
    "negative": "#C62828",
    "neutral": "#9E9E9E",
    "accent": "#1565C0",
    "accent2": "#EF6C00",
    "muted": "#546E7A",
}

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def savefig(fig: plt.Figure, name: str) -> None:
    out = FIGURES / name
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out.relative_to(ROOT.parent)}")


def fig_label_distribution() -> None:
    df = pd.read_csv(TABLES / "label_distribution.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))

    sent = df[df.label_type == "Sentiment"]
    colors = [PALETTE["positive"] if lab == "Positive" else PALETTE["negative"] for lab in sent.label]
    axes[0].bar(sent.label, sent["count"], color=colors)
    axes[0].set_title("Dataset 1 - Sentiment distribution (n=75,074)")
    axes[0].set_ylabel("Reviews")
    for i, (c, p) in enumerate(zip(sent["count"], sent.percentage)):
        axes[0].text(i, c + 800, f"{c:,}\n({p}%)", ha="center", fontsize=9)

    emo = df[df.label_type == "Emotion"]
    emo_colors = {"Happy": "#2E7D32", "Love": "#00897B", "Sadness": "#5C6BC0", "Anger": "#C62828", "Fear": "#6A1B9A"}
    axes[1].bar(emo.label, emo["count"], color=[emo_colors[l] for l in emo.label])
    axes[1].set_title("Dataset 1 - Emotion distribution (n=75,074)")
    for i, (c, p) in enumerate(zip(emo["count"], emo.percentage)):
        axes[1].text(i, c + 500, f"{c:,}\n({p}%)", ha="center", fontsize=9)

    savefig(fig, "01_label_distribution.png")


def fig_model_comparison() -> None:
    df = pd.read_csv(TABLES / "protected_test_comparison.csv")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(df))
    width = 0.32
    ax.bar(x - width / 2, df.traditional_macro_f1, width, label="Traditional ML (selected)", color=PALETTE["muted"])
    ax.bar(x + width / 2, df.banglishbert_macro_f1, width, label="Class-weighted BanglishBERT", color=PALETTE["accent"])
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t}\n({m})" for t, m in zip(df.task, df.traditional_model)])
    ax.set_ylabel("Protected-test Macro-F1")
    ax.set_ylim(0, 1.0)
    ax.set_title("Traditional ML vs. BanglishBERT (protected test set)")
    for i, row in df.iterrows():
        ax.text(i - width / 2, row.traditional_macro_f1 + 0.015, f"{row.traditional_macro_f1:.4f}", ha="center", fontsize=9)
        ax.text(i + width / 2, row.banglishbert_macro_f1 + 0.015, f"{row.banglishbert_macro_f1:.4f}", ha="center", fontsize=9)
        ax.annotate(
            f"+{row.absolute_gain:.4f}",
            xy=(i, max(row.traditional_macro_f1, row.banglishbert_macro_f1) + 0.08),
            ha="center",
            fontsize=9,
            color=PALETTE["accent2"],
            fontweight="bold",
        )
    ax.legend(loc="lower right")
    savefig(fig, "02_model_comparison_macro_f1.png")


def fig_sentiment_confusion() -> None:
    df = pd.read_csv(TABLES / "sentiment_confusion_matrix.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    mat = df.values
    im = ax.imshow(mat, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Negative", "Positive"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Negative", "Positive"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("BanglishBERT sentiment confusion matrix\n(protected test, n=5,955)")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{mat[i, j]:,}", ha="center", va="center",
                     color="white" if mat[i, j] > mat.max() / 2 else "black", fontsize=13, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    savefig(fig, "03_sentiment_confusion_matrix.png")


def fig_emotion_classwise() -> None:
    df = pd.read_csv(TABLES / "banglishbert_emotion_classwise.csv")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = {"Happy": "#2E7D32", "Love": "#00897B", "Sadness": "#5C6BC0", "Anger": "#C62828", "Fear": "#6A1B9A"}
    ax.bar(df.emotion, df.f1, color=[colors[e] for e in df.emotion])
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1-score")
    ax.set_title("BanglishBERT (weighted) class-wise emotion F1 - protected test")
    for i, row in df.iterrows():
        ax.text(i, row.f1 + 0.02, f"{row.f1:.4f}\n(n={int(row.support)})", ha="center", fontsize=9)
    savefig(fig, "04_emotion_classwise_f1.png")


def fig_class_weighting_effects() -> None:
    df = pd.read_csv(TABLES / "class_weighting_effects.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, task in zip(axes, ["Sentiment", "Emotion"]):
        sub = df[(df.task == task) & df.metric.isin(
            ["Macro-F1", "Negative F1"] if task == "Sentiment" else ["Macro-F1", "Fear F1", "Minority-emotion mean F1"]
        )]
        x = np.arange(len(sub))
        width = 0.35
        ax.bar(x - width / 2, sub.standard.astype(float), width, label="Standard", color=PALETTE["muted"])
        ax.bar(x + width / 2, sub.weighted.astype(float), width, label="Class-weighted", color=PALETTE["accent2"])
        ax.set_xticks(x)
        ax.set_xticklabels(sub.metric, rotation=15, ha="right")
        ax.set_ylim(0, 1)
        ax.set_title(f"{task}: standard vs. class-weighted BanglishBERT")
        ax.legend()
    savefig(fig, "05_class_weighting_effects.png")


def fig_aspect_profile() -> None:
    df = pd.read_csv(TABLES / "aspect_sentiment_distribution.csv")
    df = df.sort_values("denominator", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    y = np.arange(len(df))
    ax.barh(y, df.positive_pct, color=PALETTE["positive"], label="Positive")
    ax.barh(y, df.negative_pct, left=df.positive_pct, color=PALETTE["negative"], label="Negative")
    ax.barh(y, df.neutral_pct, left=df.positive_pct + df.negative_pct, color=PALETTE["neutral"], label="Neutral")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{a} (n={d:,})" for a, d in zip(df.aspect, df.denominator)])
    ax.set_xlabel("Share of aspect observations (%)")
    ax.set_title("WHAT: Dataset 2 aspect-sentiment profile")
    ax.legend(loc="lower right", ncol=3, fontsize=8)
    savefig(fig, "06_aspect_sentiment_profile.png")


def fig_category_negative_rate() -> None:
    df = pd.read_csv(TABLES / "category_negative_rate_top10.csv")
    fig, ax = plt.subplots(figsize=(8, 5))
    y = np.arange(len(df))[::-1]
    ax.barh(y, df.negative_rate_pct, color=PALETTE["negative"])
    ax.set_yticks(y)
    ax.set_yticklabels(df.product_category)
    ax.set_xlabel("Within-category negative rate (%)")
    ax.set_title("WHERE: Top 10 eligible categories by negative rate\n(>=100 reviews/category)")
    for yi, rate, n, tot in zip(y, df.negative_rate_pct, df.negative_reviews, df.total_category_reviews):
        ax.text(rate + 0.3, yi, f"{rate}% ({n}/{tot})", va="center", fontsize=8.5)
    savefig(fig, "07_category_negative_rate_top10.png")


def fig_dominant_emotion_status() -> None:
    df = pd.read_csv(TABLES / "dominant_negative_emotion_status.csv")
    colors = ["#5C6BC0", "#C62828", "#6A1B9A", "#9E9E9E", "#37474F"]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    wedges, _, _autotexts = ax.pie(
        df.categories,
        labels=None,
        autopct=lambda p: f"{p:.1f}%",
        colors=colors,
        startangle=90,
        pctdistance=0.8,
    )
    ax.legend(
        wedges,
        [f"{s} (n={c})" for s, c in zip(df.status, df.categories)],
        loc="center left",
        bbox_to_anchor=(1, 0.5),
        fontsize=9,
    )
    ax.set_title("HOW: Dominant negative emotion across 152 product categories")
    savefig(fig, "08_dominant_emotion_status.png")


def fig_error_patterns() -> None:
    df = pd.read_csv(TABLES / "error_patterns.csv")
    emo = df[(df.task == "Emotion") & (df.error_pattern != "Total errors")]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    y = np.arange(len(emo))[::-1]
    ax.barh(y, emo.share_pct, color=PALETTE["accent2"])
    ax.set_yticks(y)
    ax.set_yticklabels(emo.error_pattern)
    ax.set_xlabel("Share of emotion errors / relevant denominator (%)")
    ax.set_title("Principal emotion error patterns (protected test)")
    for yi, share, cnt, denom in zip(y, emo.share_pct, emo["count"], emo.denominator):
        ax.text(share + 1, yi, f"{share}% ({cnt}/{denom})", va="center", fontsize=8.5)
    savefig(fig, "09_emotion_error_patterns.png")


def main() -> None:
    fig_label_distribution()
    fig_model_comparison()
    fig_sentiment_confusion()
    fig_emotion_classwise()
    fig_class_weighting_effects()
    fig_aspect_profile()
    fig_category_negative_rate()
    fig_dominant_emotion_status()
    fig_error_patterns()


if __name__ == "__main__":
    main()
