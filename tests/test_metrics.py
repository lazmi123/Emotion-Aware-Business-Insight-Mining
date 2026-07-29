import pandas as pd
import pytest

from emotion_aware_mining.evaluation.metrics import (
    build_confusion_matrix,
    classwise_report,
    directional_confusions,
    error_summary,
    minority_emotion_mean_f1,
    overall_metrics,
)

LABELS = ["Anger", "Fear", "Happy", "Love", "Sadness"]


def test_overall_metrics_perfect_predictions():
    y = ["Happy", "Sadness", "Anger", "Fear", "Love"]
    metrics = overall_metrics(y, y)
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["weighted_f1"] == 1.0


def test_classwise_report_has_expected_columns_and_labels():
    y_true = ["Happy", "Love", "Sadness", "Anger", "Fear", "Happy"]
    y_pred = ["Happy", "Happy", "Sadness", "Anger", "Sadness", "Love"]
    report = classwise_report(y_true, y_pred, labels=LABELS)
    assert list(report.columns) == ["label", "precision", "recall", "f1", "support"]
    assert set(report["label"]) == set(LABELS)


def test_minority_emotion_mean_f1_averages_anger_sadness_fear_only():
    classwise_df = pd.DataFrame(
        {
            "label": ["Anger", "Fear", "Happy", "Love", "Sadness"],
            "f1": [0.6, 0.2, 0.8, 0.5, 0.4],
        }
    )
    result = minority_emotion_mean_f1(classwise_df)
    assert result == pytest.approx((0.6 + 0.2 + 0.4) / 3)


def test_minority_emotion_mean_f1_raises_when_labels_missing():
    classwise_df = pd.DataFrame({"label": ["Happy"], "f1": [0.9]})
    with pytest.raises(ValueError):
        minority_emotion_mean_f1(classwise_df)


def test_build_confusion_matrix_shape_and_diagonal():
    y_true = ["Happy", "Happy", "Love", "Love"]
    y_pred = ["Happy", "Love", "Love", "Love"]
    cm = build_confusion_matrix(y_true, y_pred, labels=["Happy", "Love"])
    assert cm.shape == (2, 2)
    assert cm.loc["actual_Happy", "predicted_Happy"] == 1
    assert cm.loc["actual_Happy", "predicted_Love"] == 1
    assert cm.loc["actual_Love", "predicted_Love"] == 2


def test_directional_confusions_sorted_descending():
    y_true = ["Happy"] * 5 + ["Love"] * 2
    y_pred = ["Love"] * 5 + ["Happy"] * 2
    confusions = directional_confusions(y_true, y_pred, labels=["Happy", "Love"])
    assert confusions.iloc[0]["count"] == 5
    assert confusions.iloc[0]["actual"] == "Happy"
    assert confusions.iloc[0]["predicted"] == "Love"


def test_error_summary_counts_mismatches():
    y_true = ["Positive", "Positive", "Negative", "Negative"]
    y_pred = ["Positive", "Negative", "Negative", "Positive"]
    summary = error_summary(y_true, y_pred)
    assert summary == {"total": 4, "errors": 2, "error_rate": 0.5}
