"""Materialize the canonical result tables reported in Chapters 3-4 of the thesis.

These tables are the *published, aggregate* numbers from the thesis itself
(counts, rates, and metric scores). No raw review text or private dataset
content is included anywhere in this repository -- only the summary
statistics that already appear in the manuscript.

Run with:
    python results/build_tables.py

This (re)writes every CSV under results/tables/. The CSVs are committed to
the repo so the dashboard and figures can be rebuilt without re-running this
script, but re-running it is the source of truth if a table is edited.
"""

from __future__ import annotations

import csv
from pathlib import Path

TABLES_DIR = Path(__file__).resolve().parent / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)


def write_csv(name: str, header: list[str], rows: list[list]) -> None:
    path = TABLES_DIR / name
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"wrote {path.relative_to(TABLES_DIR.parent.parent)} ({len(rows)} rows)")


def main() -> None:
    # --- Table 3.3 / 3.4 : structural audit + script distribution ---------
    write_csv(
        "dataset_audit_summary.csv",
        ["audit_item", "dataset_1", "dataset_2"],
        [
            ["Raw records", 78130, 3587],
            ["Missing original text", 0, 0],
            ["Exact duplicates removed", 3056, 0],
            ["Final records", 75074, 3587],
            ["Empty text_ml after deduplication", 243, 0],
        ],
    )

    write_csv(
        "script_type_distribution.csv",
        ["script_type", "dataset1_count", "dataset1_pct", "dataset2_count", "dataset2_pct"],
        [
            ["Bangla", 25439, 33.89, 2018, 56.26],
            ["English/Banglish", 46496, 61.93, 1141, 31.81],
            ["Mixed", 2880, 3.84, 428, 11.93],
            ["Other", 259, 0.34, 0, 0.00],
        ],
    )

    # --- Table 3.7 : final modeling partitions -----------------------------
    write_csv(
        "dataset_partitions.csv",
        ["task", "training", "validation", "protected_test", "total"],
        [
            ["Sentiment", 47637, 5955, 5955, 59547],
            ["Emotion", 46527, 5817, 5817, 58161],
        ],
    )

    # --- Table 4.1 / 4.2 : label distributions -----------------------------
    write_csv(
        "label_distribution.csv",
        ["label_type", "label", "count", "percentage"],
        [
            ["Sentiment", "Positive", 64293, 85.64],
            ["Sentiment", "Negative", 10781, 14.36],
            ["Emotion", "Happy", 44293, 59.00],
            ["Emotion", "Love", 20000, 26.64],
            ["Emotion", "Sadness", 6494, 8.65],
            ["Emotion", "Anger", 3134, 4.17],
            ["Emotion", "Fear", 1153, 1.54],
        ],
    )

    # --- Table 4.3 : traditional ML validation / protected test -----------
    write_csv(
        "traditional_ml_results.csv",
        ["metric", "sentiment_linear_svm", "emotion_logistic_regression"],
        [
            ["Selected configuration", "C=0.5, balanced", "C=2.0, balanced, one-vs-rest"],
            ["Validation Macro-F1", 0.8062, 0.4713],
            ["Test accuracy", 0.8878, 0.5989],
            ["Test Macro-F1", 0.8220, 0.4593],
            ["Test Weighted-F1", 0.8930, 0.6087],
            ["Negative precision", 0.6364, ""],
            ["Negative recall", 0.8127, ""],
            ["Negative F1", 0.7138, ""],
            ["Minority-emotion mean F1", "", 0.3639],
            ["Anger F1", "", 0.4829],
            ["Fear F1", "", 0.1435],
            ["Happy F1", "", 0.7012],
            ["Love F1", "", 0.5033],
            ["Sadness F1", "", 0.4655],
        ],
    )

    # --- Table 4.4 : BanglishBERT sentiment standard vs weighted -----------
    write_csv(
        "banglishbert_sentiment_results.csv",
        ["evaluation_stage", "metric", "standard", "weighted_selected"],
        [
            ["Validation", "Accuracy", 0.9275, 0.9270],
            ["Validation", "Macro-F1", 0.8765, 0.8787],
            ["Validation", "Negative recall", 0.8283, 0.8605],
            ["Validation", "Negative F1", 0.7972, 0.8022],
            ["Validation", "Missed Negative reviews", 176, 143],
            ["Validation", "False complaint alerts", 256, 292],
            ["Protected test", "Accuracy", "", 0.9318],
            ["Protected test", "Macro precision", "", 0.8679],
            ["Protected test", "Macro recall", "", 0.9105],
            ["Protected test", "Macro-F1", "", 0.8871],
            ["Protected test", "Weighted-F1", "", 0.9337],
            ["Negative class", "Precision", "", 0.7621],
            ["Negative class", "Recall", "", 0.8780],
            ["Negative class", "F1", "", 0.8160],
            ["Negative class", "Support", "", 1025],
            ["Positive class", "Precision", "", 0.9738],
            ["Positive class", "Recall", "", 0.9430],
            ["Positive class", "F1", "", 0.9582],
            ["Positive class", "Support", "", 4930],
        ],
    )

    write_csv(
        "sentiment_confusion_matrix.csv",
        ["actual", "predicted_negative", "predicted_positive"],
        [
            ["Negative", 900, 125],
            ["Positive", 281, 4649],
        ],
    )

    # --- Table 4.5 / 4.6 / 4.7 : BanglishBERT emotion ----------------------
    write_csv(
        "banglishbert_emotion_validation.csv",
        ["metric", "standard", "weighted"],
        [
            ["Accuracy", 0.6976, 0.6490],
            ["Balanced accuracy", 0.4954, 0.5705],
            ["Macro-F1", 0.4963, 0.5462],
            ["Minority-emotion mean F1", 0.3854, 0.4807],
            ["Fear F1", 0.0320, 0.2512],
        ],
    )

    write_csv(
        "banglishbert_emotion_protected_test.csv",
        ["metric", "result"],
        [
            ["Test reviews", 5817],
            ["Accuracy", 0.6515],
            ["Macro-F1", 0.5352],
            ["Weighted-F1", 0.6604],
            ["Minority-emotion mean F1", 0.4572],
            ["Fear F1", 0.2174],
            ["Fear support", 110],
        ],
    )

    write_csv(
        "banglishbert_emotion_classwise.csv",
        ["emotion", "precision", "recall", "f1", "support"],
        [
            ["Anger", 0.6111, 0.5574, 0.5830, 296],
            ["Fear", 0.2083, 0.2273, 0.2174, 110],
            ["Happy", 0.8119, 0.6655, 0.7315, 3444],
            ["Love", 0.5019, 0.6669, 0.5728, 1354],
            ["Sadness", 0.5031, 0.6607, 0.5712, 613],
        ],
    )

    # --- Table 4.8 / 4.9 : traditional vs transformer comparison ----------
    write_csv(
        "protected_test_comparison.csv",
        ["task", "traditional_model", "traditional_macro_f1", "banglishbert_macro_f1", "absolute_gain"],
        [
            ["Sentiment", "Linear SVM", 0.8220, 0.8871, 0.0650],
            ["Emotion", "Logistic Regression", 0.4593, 0.5352, 0.0759],
        ],
    )

    write_csv(
        "validation_to_test_generalization.csv",
        ["task", "validation_macro_f1", "test_macro_f1", "change"],
        [
            ["Sentiment", 0.8787, 0.8871, 0.0084],
            ["Emotion", 0.5462, 0.5352, -0.0111],
        ],
    )

    # --- Table 4.10 : class-weighting effects ------------------------------
    write_csv(
        "class_weighting_effects.csv",
        ["task", "metric", "standard", "weighted", "observed_effect"],
        [
            ["Sentiment", "Accuracy", 0.9275, 0.9270, "Slight decrease"],
            ["Sentiment", "Macro-F1", 0.8765, 0.8787, "Improved"],
            ["Sentiment", "Negative precision", 0.7683, 0.7513, "Decreased"],
            ["Sentiment", "Negative recall", 0.8283, 0.8605, "Improved"],
            ["Sentiment", "Negative F1", 0.7972, 0.8022, "Improved"],
            ["Sentiment", "Missed Negative reviews", 176, 143, "Reduced"],
            ["Sentiment", "False complaint alerts", 256, 292, "Increased"],
            ["Emotion", "Accuracy", 0.6976, 0.6490, "Decreased"],
            ["Emotion", "Balanced accuracy", 0.4954, 0.5705, "Improved"],
            ["Emotion", "Macro-F1", 0.4963, 0.5462, "Improved"],
            ["Emotion", "Weighted-F1", 0.6844, 0.6574, "Decreased"],
            ["Emotion", "Minority-emotion mean F1", 0.3854, 0.4807, "Improved"],
            ["Emotion", "Fear F1", 0.0320, 0.2512, "Substantially improved"],
        ],
    )

    # --- Table 4.11 : principal error patterns -----------------------------
    write_csv(
        "error_patterns.csv",
        ["task", "error_pattern", "count", "denominator", "denominator_label", "share_pct"],
        [
            ["Sentiment", "Total errors", 406, 5955, "test reviews", 6.82],
            ["Sentiment", "Negative -> Positive", 125, 406, "sentiment errors", 30.79],
            ["Sentiment", "Positive -> Negative", 281, 406, "sentiment errors", 69.21],
            ["Emotion", "Total errors", 2027, 5817, "test reviews", 34.85],
            ["Emotion", "Happy -> Love", 880, 2027, "emotion errors", 43.41],
            ["Emotion", "Love -> Happy", 415, 2027, "emotion errors", 20.47],
            ["Emotion", "Happy <-> Love combined", 1295, 2027, "emotion errors", 63.89],
            ["Emotion", "Fear errors", 85, 110, "Fear reviews", 77.27],
            ["Emotion", "Five largest directional confusions", 1712, 2027, "emotion errors", 84.46],
        ],
    )

    # --- Table 4.12 : Dataset 2 WHAT evidence ------------------------------
    write_csv(
        "aspect_prevalence.csv",
        ["aspect", "aspect_observations", "share_of_5399_obs_pct", "source_records", "share_of_3587_records_pct"],
        [
            ["Product quality", 3541, 65.59, 3534, 98.52],
            ["Price", 969, 17.95, 968, 26.99],
            ["Delivery", 515, 9.54, 515, 14.36],
            ["Seller service", 229, 4.24, 229, 6.38],
            ["Packaging", 145, 2.69, 145, 4.04],
        ],
    )

    write_csv(
        "aspect_sentiment_distribution.csv",
        ["aspect", "positive_n", "positive_pct", "negative_n", "negative_pct", "neutral_n", "neutral_pct", "denominator"],
        [
            ["Product quality", 2747, 77.58, 516, 14.57, 278, 7.85, 3541],
            ["Price", 814, 84.00, 25, 2.58, 130, 13.42, 969],
            ["Delivery", 420, 81.55, 89, 17.28, 6, 1.17, 515],
            ["Seller service", 215, 93.89, 12, 5.24, 2, 0.87, 229],
            ["Packaging", 94, 64.83, 46, 31.72, 5, 3.45, 145],
        ],
    )

    # --- Table 4.13 : WHERE evidence, top category negative rate ----------
    write_csv(
        "category_negative_rate_top10.csv",
        ["rank", "product_category", "negative_reviews", "total_category_reviews", "negative_rate_pct"],
        [
            [1, "Motorcycle Parts & Spares", 97, 340, 28.53],
            [2, "Fruits, Meat & Frozen", 515, 2051, 25.11],
            [3, "Camera Accessories", 49, 201, 24.38],
            [4, "Team Sports", 110, 487, 22.59],
            [5, "Kids Watches", 42, 189, 22.22],
            [6, "Cookware", 316, 1431, 22.08],
            [7, "Boxing, Martial Arts & MMA", 22, 102, 21.57],
            [8, "Bath", 49, 236, 20.76],
            [9, "Travel Bags", 35, 169, 20.71],
            [10, "Vehicle Care", 38, 189, 20.11],
        ],
    )

    # --- Table 4.14 / 4.15 / 4.16 / 4.17 : HOW evidence --------------------
    write_csv(
        "negative_emotion_totals.csv",
        ["emotion", "total"],
        [
            ["Anger", 3134],
            ["Sadness", 6494],
            ["Fear", 1153],
        ],
    )

    write_csv(
        "category_emotion_contribution.csv",
        ["emotion", "leading_category", "category_count", "total_emotion_count", "share_of_emotion_total_pct"],
        [
            ["Anger", "Watches", 304, 3134, 9.70],
            ["Sadness", "Tools, DIY & Outdoor", 940, 6494, 14.48],
            ["Fear", "Watches", 125, 1153, 10.84],
        ],
    )

    write_csv(
        "supported_within_category_emotion.csv",
        ["emotion", "leading_supported_category", "emotion_annotations", "category_negative_reviews", "within_category_share_pct"],
        [
            ["Anger", "Feeding", 31, 37, 83.78],
            ["Sadness", "Camping & Hiking", 32, 32, 100.00],
            ["Fear", "True Wireless Earbuds", 26, 51, 50.98],
        ],
    )

    write_csv(
        "dominant_negative_emotion_status.csv",
        ["status", "categories", "share_of_152_categories_pct"],
        [
            ["Sadness dominant", 84, 55.26],
            ["Anger dominant", 26, 17.11],
            ["Fear dominant", 10, 6.58],
            ["Tied dominant emotions", 7, 4.61],
            ["Not applicable (no Negative reviews)", 25, 16.45],
        ],
    )

    # --- Table 4.19 : research question summary ----------------------------
    write_csv(
        "research_question_summary.csv",
        ["research_question", "main_finding", "key_evidence", "required_boundary"],
        [
            [
                "RQ1: Sentiment classification",
                "Weighted BanglishBERT outperformed Linear SVM",
                "Macro-F1: 0.8871 vs 0.8220; gain: 0.0650; Negative F1: 0.8160",
                "Result applies to the fixed protected test partition",
            ],
            [
                "RQ2: Emotion classification",
                "Weighted BanglishBERT outperformed Logistic Regression",
                "Macro-F1: 0.5352 vs 0.4593; gain: 0.0759",
                "Performance remained uneven and weakest for Fear",
            ],
            [
                "RQ3: Class weighting",
                "Weighting improved minority-sensitive performance in both tasks",
                "Higher Negative recall/F1; higher minority-emotion and Fear F1",
                "Precision, accuracy, Weighted-F1, and false-alert trade-offs remained",
            ],
            [
                "RQ4: Business evidence",
                "Separate WHAT, WHERE, and HOW evidence supported eight controlled themes",
                "Dataset 2 aspects; Dataset 1 categories and negative emotions; 18 indicators; 4 pilot designs",
                "No row linkage, causal claim, pooled estimate, or deployment conclusion",
            ],
        ],
    )


if __name__ == "__main__":
    main()
