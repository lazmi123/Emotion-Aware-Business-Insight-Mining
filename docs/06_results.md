# Results

Full detail: Chapter 4 of the [thesis PDF](../paper). Every number below is
reproduced verbatim in [`results/tables/`](../results/tables) and plotted in
[`results/figures/`](../results/figures) and the
[interactive dashboard](../dashboard).

## RQ1 — Sentiment classification: BanglishBERT vs. traditional ML

![Model comparison](../results/figures/02_model_comparison_macro_f1.png)

| Metric | Linear SVM (traditional) | Weighted BanglishBERT | Gain |
|---|---|---|---|
| Protected-test accuracy | 0.8878 | 0.9318 | +0.0440 |
| **Protected-test Macro-F1** | **0.8220** | **0.8871** | **+0.0650** |
| Protected-test Weighted-F1 | 0.8930 | 0.9337 | +0.0407 |
| Negative precision | 0.6364 | 0.7621 | +0.1257 |
| Negative recall | 0.8127 | 0.8780 | +0.0653 |
| Negative F1 | 0.7138 | 0.8160 | +0.1022 |

BanglishBERT's confusion matrix on the protected test set (n=5,955):

![Sentiment confusion matrix](../results/figures/03_sentiment_confusion_matrix.png)

- Missed Negative reviews (Negative → Positive): **125**
- False complaint alerts (Positive → Negative): **281**
- Total errors: 406 / 5,955 (6.82%)

## RQ2 — Emotion classification: BanglishBERT vs. traditional ML

| Metric | Logistic Regression (traditional) | Weighted BanglishBERT | Gain |
|---|---|---|---|
| Protected-test accuracy | 0.5989 | 0.6515 | +0.0526 |
| **Protected-test Macro-F1** | **0.4593** | **0.5352** | **+0.0759** |
| Protected-test Weighted-F1 | 0.6087 | 0.6604 | +0.0517 |
| Minority-emotion mean F1 (Anger/Sadness/Fear) | 0.3639 | 0.4572 | +0.0933 |

Class-wise BanglishBERT emotion F1 (protected test):

![Emotion class-wise F1](../results/figures/04_emotion_classwise_f1.png)

| Emotion | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Anger | 0.6111 | 0.5574 | 0.5830 | 296 |
| **Fear** | 0.2083 | 0.2273 | **0.2174** | 110 |
| Happy | 0.8119 | 0.6655 | 0.7315 | 3,444 |
| Love | 0.5019 | 0.6669 | 0.5728 | 1,354 |
| Sadness | 0.5031 | 0.6607 | 0.5712 | 613 |

Fear remained the weakest class by a wide margin — its 110-example support
means this result should be treated as exploratory rather than a stable
estimate.

**Principal emotion error patterns:**

![Emotion error patterns](../results/figures/09_emotion_error_patterns.png)

- Happy ↔ Love confusion accounted for **63.89%** of all 2,027 emotion
  errors (Happy→Love: 880; Love→Happy: 415).
- The five largest directional confusions together accounted for **84.46%**
  of all emotion errors.
- Fear had the highest within-class error rate: 85 of 110 Fear reviews
  (**77.27%**) were misclassified.

## RQ3 — Effect of class-weighted training

![Class weighting effects](../results/figures/05_class_weighting_effects.png)

| Task | Metric | Standard | Weighted | Effect |
|---|---|---|---|---|
| Sentiment | Macro-F1 | 0.8765 | 0.8787 | Improved |
| Sentiment | Negative recall | 0.8283 | 0.8605 | Improved |
| Sentiment | Negative F1 | 0.7972 | 0.8022 | Improved |
| Sentiment | Missed Negative reviews | 176 | 143 | Reduced |
| Sentiment | False complaint alerts | 256 | 292 | **Increased (trade-off)** |
| Emotion | Balanced accuracy | 0.4954 | 0.5705 | Improved |
| Emotion | Macro-F1 | 0.4963 | 0.5462 | Improved |
| Emotion | Minority-emotion mean F1 | 0.3854 | 0.4807 | Improved |
| Emotion | Fear F1 | 0.0320 | 0.2512 | **Substantially improved** |
| Emotion | Accuracy | 0.6976 | 0.6490 | **Decreased (trade-off)** |

Class weighting was **useful but not uniformly beneficial**: it improved
minority-class recognition in both tasks at the cost of some precision,
accuracy, or false-alert volume. The weighted configuration was selected
for both tasks because validation Macro-F1 (the primary selection metric)
improved.

## RQ4 — WHAT · WHERE · HOW business evidence

### WHAT — Dataset 2 aspects

![Aspect-sentiment profile](../results/figures/06_aspect_sentiment_profile.png)

- **Product quality**: broadest reach (98.5% of 3,587 source records;
  3,541 of 5,399 observations) and largest absolute Negative volume (516).
- **Packaging**: highest within-aspect Negative rate — 46/145 (31.7%) —
  but with limited support (n=145).
- **Seller service** (215/229, 93.9% Positive) and **Price** (814/969,
  84.0% Positive) showed comparatively strong Positive profiles.

### WHERE — Dataset 1 product categories

![Category negative rate](../results/figures/07_category_negative_rate_top10.png)

- **103 of 152 categories** met the ≥100-review eligibility threshold for a
  supported negative-rate comparison.
- **Motorcycle Parts & Spares** had the highest eligible negative rate:
  97/340 (**28.53%**).
- **Tools, DIY & Outdoor** contributed the largest Negative-review *volume*
  (1,226 of 10,781) — a different ranking from the rate view above, by
  design (Sec. 3.7.2).
- Cookware and Fruits, Meat & Frozen appeared in *both* the top-10 volume
  and top-10 rate views.

### HOW — Dataset 1 negative emotions

![Dominant negative emotion](../results/figures/08_dominant_emotion_status.png)

- Of 10,781 Negative reviews: **Sadness 6,494**, **Anger 3,134**, **Fear
  1,153**.
- **Sadness** was the unique dominant negative emotion in **84 of 152**
  categories (55.26%); **Anger** in 26 (17.11%); **Fear** in only 10
  (6.58%); 7 categories tied; 25 had no Negative reviews.
- Watches contributed the largest share of both total Anger (9.70%) and
  total Fear (10.84%) volume; Tools, DIY & Outdoor contributed the largest
  share of total Sadness volume (14.48%).

### Eight controlled business themes

The evidence above was organized into **8 controlled themes** (T01–T08,
Table 4.18 of the thesis), each retaining its numerator, denominator,
support condition, and explicit **allowed vs. prohibited interpretation** —
for example, T01 (broad aspect concern) is well supported but explicitly
prohibits inferring that Product quality was predominantly Negative or
connecting it to a Dataset 1 category. This bounded-claim structure is the
core methodological contribution of the business-insight layer; see
[`07_system_architecture.md`](07_system_architecture.md) for the full
interpretation-boundary table.

## Summary by research question

| RQ | Main finding | Required boundary |
|---|---|---|
| RQ1 | Weighted BanglishBERT outperformed Linear SVM: Macro-F1 0.8871 vs. 0.8220 (+0.0650) | Applies to the fixed protected-test partition only |
| RQ2 | Weighted BanglishBERT outperformed Logistic Regression: Macro-F1 0.5352 vs. 0.4593 (+0.0759) | Performance remained uneven and weakest for Fear |
| RQ3 | Weighting improved minority-sensitive performance in both tasks | Precision / accuracy / false-alert trade-offs remained |
| RQ4 | Separate WHAT / WHERE / HOW evidence supported 8 controlled themes | No row linkage, causal claim, pooled estimate, or deployment conclusion |

All figures are regenerated from `results/tables/*.csv` by
[`results/generate_figures.py`](../results/generate_figures.py) — run it
yourself to verify every number and chart in this document.
