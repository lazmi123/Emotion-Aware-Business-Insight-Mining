"""CLI: fine-tune BanglishBERT with standard or class-weighted cross-entropy.

Requires the optional training dependencies (torch, transformers, datasets,
accelerate) -- see requirements-training.txt. Not required for the rest of
this repository (evaluation, business-insight synthesis, dashboard).

Example:
    python -m emotion_aware_mining.pipeline.train_banglishbert \\
        --data data/processed/dataset1_emotion.csv \\
        --text-col text_transformer --label-col emotion \\
        --labels Anger Fear Happy Love Sadness \\
        --weighted --out-dir runs/emotion_weighted
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from emotion_aware_mining.models.banglishbert import (
    TokenizedDataset,
    compute_class_weights,
    load_tokenizer_and_model,
    tokenize_texts,
    train_banglishbert,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--text-col", default="text_transformer")
    parser.add_argument("--label-col", required=True)
    parser.add_argument("--labels", nargs="+", required=True, help="Ordered label names, e.g. Negative Positive")
    parser.add_argument("--weighted", action="store_true", help="Use class-weighted cross-entropy (Eq. 3.12)")
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    label_to_id = {label: idx for idx, label in enumerate(args.labels)}

    df = pd.read_csv(args.data)
    df["label_id"] = df[args.label_col].map(label_to_id)

    train_df = df[df["split"] == "train"]
    validation_df = df[df["split"] == "validation"]

    tokenizer, _ = load_tokenizer_and_model(num_labels=len(args.labels))
    train_encodings = tokenize_texts(tokenizer, train_df[args.text_col].tolist())
    validation_encodings = tokenize_texts(tokenizer, validation_df[args.text_col].tolist())

    train_dataset = TokenizedDataset(train_encodings, train_df["label_id"].tolist())
    validation_dataset = TokenizedDataset(validation_encodings, validation_df["label_id"].tolist())

    class_weights = None
    if args.weighted:
        class_weights = compute_class_weights(train_df["label_id"].to_numpy(), num_classes=len(args.labels))
        print(f"Class weights (training-only frequencies): {np.round(class_weights, 4)}")

    trainer = train_banglishbert(
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        num_labels=len(args.labels),
        output_dir=args.out_dir,
        class_weights=class_weights,
    )
    metrics = trainer.evaluate()
    print("Final validation metrics:", metrics)


if __name__ == "__main__":
    main()
