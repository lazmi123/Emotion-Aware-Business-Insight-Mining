"""Evaluation metrics (Sec. 3.13 / Equations 3.13-3.20).

Accuracy alone is not used for model selection because both tasks are
imbalanced (Sec. 2.6, 3.17.2): a classifier can score well while ignoring
minority classes. Macro-F1 is therefore the primary selection metric, and
class-wise / minority-emotion metrics are always reported alongside it.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from emotion_aware_mining.config import NEGATIVE_EMOTIONS


def overall_metrics(y_true: Sequence, y_pred: Sequence, average: str = "macro") -> dict:
    """Accuracy, balanced accuracy, Macro-F1, and Weighted-F1 (Eq. 3.13-3.16)."""

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
    }


def classwise_report(y_true: Sequence, y_pred: Sequence, labels: Sequence[str]) -> pd.DataFrame:
    """Per-class precision/recall/F1/support (Eq. 3.17-3.19) as a tidy DataFrame."""

    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    rows = []
    for label in labels:
        stats = report[str(label)] if str(label) in report else report[label]
        rows.append(
            {
                "label": label,
                "precision": stats["precision"],
                "recall": stats["recall"],
                "f1": stats["f1-score"],
                "support": int(stats["support"]),
            }
        )
    return pd.DataFrame(rows)


def minority_emotion_mean_f1(classwise_df: pd.DataFrame, minority_labels: Sequence[str] = NEGATIVE_EMOTIONS) -> float:
    """Mean F1 across Anger, Sadness, and Fear (Eq. 3.20)."""

    subset = classwise_df[classwise_df["label"].isin(minority_labels)]
    if subset.empty:
        raise ValueError(f"None of {minority_labels} found in classwise_df['label']")
    return float(subset["f1"].mean())


def build_confusion_matrix(y_true: Sequence, y_pred: Sequence, labels: Sequence[str]) -> pd.DataFrame:
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    return pd.DataFrame(matrix, index=[f"actual_{l}" for l in labels], columns=[f"predicted_{l}" for l in labels])


def directional_confusions(y_true: Sequence, y_pred: Sequence, labels: Sequence[str]) -> pd.DataFrame:
    """Every off-diagonal (actual -> predicted) confusion pair, sorted by count descending.

    Used to reproduce findings such as "Happy predicted as Love in 880 cases"
    (Sec. 4.8.2-4.8.3).
    """

    cm = build_confusion_matrix(y_true, y_pred, labels)
    rows = []
    for actual in labels:
        for predicted in labels:
            if actual == predicted:
                continue
            count = int(cm.loc[f"actual_{actual}", f"predicted_{predicted}"])
            if count > 0:
                rows.append({"actual": actual, "predicted": predicted, "count": count})
    return pd.DataFrame(rows).sort_values("count", ascending=False).reset_index(drop=True)


def error_summary(y_true: Sequence, y_pred: Sequence) -> dict:
    """Total error count and share, matching Table 4.11's top-level rows."""

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    errors = int((y_true != y_pred).sum())
    return {"total": n, "errors": errors, "error_rate": errors / n if n else float("nan")}


def confidence_gap(correct_confidences: Sequence[float], incorrect_confidences: Sequence[float]) -> dict:
    """Mean prediction confidence split by correctness (Sec. 3.14.1).

    Confidence here means the model's own predicted-class probability; it is
    a relative signal, not a calibrated probability of correctness.
    """

    return {
        "mean_confidence_correct": float(np.mean(correct_confidences)) if len(correct_confidences) else float("nan"),
        "mean_confidence_incorrect": float(np.mean(incorrect_confidences)) if len(incorrect_confidences) else float("nan"),
        "n_correct": len(correct_confidences),
        "n_incorrect": len(incorrect_confidences),
    }
