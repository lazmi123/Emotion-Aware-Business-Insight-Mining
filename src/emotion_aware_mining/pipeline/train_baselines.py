"""CLI: train and select the traditional machine-learning baselines.

Example:
    python -m emotion_aware_mining.pipeline.train_baselines \\
        --data data/processed/dataset1_sentiment.csv \\
        --task sentiment --text-col text_ml --label-col sentiment \\
        --out results/tables/traditional_ml_results_regenerated.csv

The input CSV is expected to already contain a `split` column with values
{"train", "validation", "test"}, produced by
`emotion_aware_mining.data.splitting`.
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from emotion_aware_mining.evaluation.metrics import classwise_report, overall_metrics
from emotion_aware_mining.features.tfidf import fit_transform_partitions
from emotion_aware_mining.models.traditional_baselines import run_traditional_baseline_search


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="CSV with text/label/split columns")
    parser.add_argument("--task", required=True, choices=["sentiment", "emotion"])
    parser.add_argument("--text-col", default="text_ml")
    parser.add_argument("--label-col", required=True)
    parser.add_argument("--out", default=None, help="Optional path to dump the protected-test metrics as JSON")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.data)

    train = df[df["split"] == "train"]
    validation = df[df["split"] == "validation"]
    test = df[df["split"] == "test"]

    _, x_train, x_validation, x_test = fit_transform_partitions(
        train[args.text_col].tolist(), validation[args.text_col].tolist(), test[args.text_col].tolist()
    )

    best = run_traditional_baseline_search(
        x_train, train[args.label_col], x_validation, validation[args.label_col], task=args.task
    )
    print(f"Selected model: {best.model_name} {best.params} (validation Macro-F1={best.validation_macro_f1:.4f})")

    test_predictions = best.estimator.predict(x_test)
    test_metrics = overall_metrics(test[args.label_col], test_predictions)
    labels = sorted(df[args.label_col].unique())
    classwise = classwise_report(test[args.label_col], test_predictions, labels=labels)

    print("\nProtected-test metrics:")
    for key, value in test_metrics.items():
        print(f"  {key}: {value:.4f}")
    print("\nClass-wise results:")
    print(classwise.to_string(index=False))

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "selected_model": best.model_name,
                    "params": best.params,
                    "validation_macro_f1": best.validation_macro_f1,
                    "test_metrics": test_metrics,
                    "classwise": classwise.to_dict(orient="records"),
                },
                fh,
                indent=2,
            )
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
