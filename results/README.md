# Results

This directory is the single source of truth for every number and chart
quoted in [`docs/06_results.md`](../docs/06_results.md), the
[dashboard](../dashboard), and the [slide deck](../slides). Everything here
is derived from the **published, aggregate** tables reported in Chapters 3
and 4 of the thesis — no raw review text is used or required.

## Layout

```
results/
├── build_tables.py       # (re)writes every CSV in tables/ from hard-coded thesis values
├── generate_figures.py   # (re)renders every PNG in figures/ from tables/
├── tables/                # 21 CSVs: dataset stats, model metrics, confusion
│                          # matrices, aspect/category/emotion evidence
└── figures/               # 9 PNG charts generated from tables/
```

## Regenerating everything

```bash
pip install -r ../requirements.txt
python build_tables.py       # -> results/tables/*.csv
python generate_figures.py   # -> results/figures/*.png
```

## Table index

| File | Thesis table | Contents |
|---|---|---|
| `dataset_audit_summary.csv` | 3.3 | Raw/cleaned record counts per dataset |
| `script_type_distribution.csv` | 3.4 | Bangla / English-Banglish / Mixed / Other |
| `dataset_partitions.csv` | 3.7 | Train/validation/test sizes per task |
| `label_distribution.csv` | 4.1–4.2 | Sentiment & emotion label counts/percentages |
| `traditional_ml_results.csv` | 4.3 | Selected traditional baseline validation/test metrics |
| `banglishbert_sentiment_results.csv` | 4.4 | Standard vs. weighted sentiment BanglishBERT |
| `sentiment_confusion_matrix.csv` | Fig. 4.6 | 2×2 protected-test confusion matrix |
| `banglishbert_emotion_validation.csv` | 4.5 | Standard vs. weighted emotion validation metrics |
| `banglishbert_emotion_protected_test.csv` | 4.6 | Selected weighted-model protected-test metrics |
| `banglishbert_emotion_classwise.csv` | 4.7 | Per-emotion precision/recall/F1/support |
| `protected_test_comparison.csv` | 4.8 | Traditional vs. BanglishBERT Macro-F1 per task |
| `validation_to_test_generalization.csv` | 4.9 | Validation→test Macro-F1 change |
| `class_weighting_effects.csv` | 4.10 | Standard vs. weighted, both tasks, all key metrics |
| `error_patterns.csv` | 4.11 | Principal sentiment/emotion error patterns |
| `aspect_prevalence.csv` | 4.12 (panel A) | Dataset 2 aspect observation counts/shares |
| `aspect_sentiment_distribution.csv` | 4.12 (panel B) | Positive/Negative/Neutral share per aspect |
| `category_negative_rate_top10.csv` | 4.13 | Top 10 eligible categories by negative rate |
| `negative_emotion_totals.csv` | 4.14 | Global Anger/Sadness/Fear totals |
| `category_emotion_contribution.csv` | 4.15 | Leading category per emotion (global share) |
| `supported_within_category_emotion.csv` | 4.16 | Leading supported category per emotion (within-category share) |
| `dominant_negative_emotion_status.csv` | 4.17 | Dominant-emotion status across 152 categories |
| `research_question_summary.csv` | 4.19 | One-line finding + evidence + boundary per RQ |

## Figure index

| File | Shows |
|---|---|
| `01_label_distribution.png` | Dataset 1 sentiment & emotion label counts |
| `02_model_comparison_macro_f1.png` | Traditional ML vs. BanglishBERT, both tasks |
| `03_sentiment_confusion_matrix.png` | BanglishBERT sentiment confusion matrix |
| `04_emotion_classwise_f1.png` | Per-emotion F1 (weighted BanglishBERT) |
| `05_class_weighting_effects.png` | Standard vs. weighted, key metrics |
| `06_aspect_sentiment_profile.png` | WHAT: aspect-sentiment stacked bars |
| `07_category_negative_rate_top10.png` | WHERE: top categories by negative rate |
| `08_dominant_emotion_status.png` | HOW: dominant-emotion pie chart |
| `09_emotion_error_patterns.png` | Principal emotion confusion directions |
