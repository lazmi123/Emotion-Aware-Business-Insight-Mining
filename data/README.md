# Data

No raw review text is stored in this repository. Both source datasets are
third-party, publicly released research datasets with their own licensing
terms; they must be downloaded directly from their original sources.

## Dataset 1 — sentiment & emotion classification

**A Comprehensive Dataset for Sentiment and Emotion Classification from
Bangladesh E-Commerce Reviews**
Rashid, M. R. A., Hasan, K. F., Hasan, R., Das, A., Sultana, M., & Hasan, M.
(2024). *Data in Brief*, 53, 110052.
DOI: [10.1016/j.dib.2024.110052](https://doi.org/10.1016/j.dib.2024.110052)

- 78,130 Daraz and Pickaboo reviews across 152 product categories.
- Fields used in this project: review text, sentiment (Positive/Negative),
  emotion (Happy/Love/Sadness/Anger/Fear), product category, rating,
  source platform.
- After structural cleaning (`docs/03_dataset.md`), 75,074 reviews remain
  for exploratory analysis, with 59,547 used for sentiment modeling and
  58,161 for emotion modeling.

## Dataset 2 — aspect-based sentiment annotations

**Bangla and Banglish E-Commerce Reviews Dataset for Aspect-Based
Sentiment Analysis**
Shakil, M. N., & Talukder, M. A. I. (2025). *Mendeley Data*, V1.
DOI: [10.17632/n4n5y34p3s.1](https://doi.org/10.17632/n4n5y34p3s.1)

- 3,587 manually annotated Bangla/Banglish Daraz electronics reviews.
- Five approved aspect labels: Product quality, Price, Delivery, Packaging,
  Seller service, each with a Positive/Negative/Neutral sentiment.
- Expanded to long format for analysis: 5,399 aspect observations, 5,391
  unique source-aspect pairs (8 with conflicting sentiment labels).

## Directory layout expected by the pipeline scripts

```
data/
├── raw/
│   ├── dataset1_reviews.csv          # download from the DOI above
│   └── dataset2_aspects_long.csv     # download + convert to long format
└── processed/
    ├── dataset1_sentiment.csv        # produced by the preprocessing pipeline
    └── dataset1_emotion.csv          # produced by the preprocessing pipeline
```

Run the preprocessing pipeline described in `docs/04_methodology.md` and
`src/emotion_aware_mining/data/` to turn the raw downloads into the
`processed/` CSVs consumed by `src/emotion_aware_mining/pipeline/`.

## What *is* committed to this repository

Only the **aggregate, published summary statistics** from the thesis
(label distributions, model metrics, confusion matrices, aspect/category/
emotion tables) live in [`results/tables/`](../results/tables). These
numbers already appear in the manuscript (`paper/`) and contain no
individual review text, reviewer identity, or other row-level information.
