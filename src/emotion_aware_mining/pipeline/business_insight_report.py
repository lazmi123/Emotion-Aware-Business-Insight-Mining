"""CLI: regenerate the WHAT-WHERE-HOW evidence tables from raw datasets.

Example:
    python -m emotion_aware_mining.pipeline.business_insight_report \\
        --dataset1 data/raw/dataset1_reviews.csv \\
        --dataset2 data/raw/dataset2_aspects_long.csv \\
        --out-dir results/tables
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from emotion_aware_mining.evaluation.business_insight import (
    aspect_prevalence,
    aspect_sentiment_distribution,
    category_contribution_to_emotion_volume,
    category_negative_volume_and_rate,
    dominant_negative_emotion_per_category,
    negative_emotion_totals,
    within_category_emotion_share,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset1", required=True, help="Dataset 1 review-level CSV (sentiment/emotion/category)")
    parser.add_argument("--dataset2", required=True, help="Dataset 2 long-format aspect-observation CSV")
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset1 = pd.read_csv(args.dataset1)
    dataset2 = pd.read_csv(args.dataset2)
    negative = dataset1[dataset1["sentiment"] == "Negative"]

    aspect_prevalence(dataset2).to_csv(out_dir / "aspect_prevalence_regenerated.csv", index=False)
    aspect_sentiment_distribution(dataset2).to_csv(out_dir / "aspect_sentiment_distribution_regenerated.csv", index=False)
    category_negative_volume_and_rate(dataset1).to_csv(out_dir / "category_negative_rate_regenerated.csv", index=False)
    negative_emotion_totals(negative).to_csv(out_dir / "negative_emotion_totals_regenerated.csv")
    category_contribution_to_emotion_volume(negative).to_csv(
        out_dir / "category_emotion_contribution_regenerated.csv", index=False
    )
    within_category_emotion_share(negative).to_csv(out_dir / "within_category_emotion_share_regenerated.csv", index=False)
    dominant_negative_emotion_per_category(negative).to_csv(
        out_dir / "dominant_negative_emotion_regenerated.csv", index=False
    )
    print(f"WHAT-WHERE-HOW tables regenerated in {out_dir}")


if __name__ == "__main__":
    main()
