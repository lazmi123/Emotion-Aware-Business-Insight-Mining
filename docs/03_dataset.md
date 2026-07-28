# Dataset

Two independently sourced, publicly available Bangladeshi e-commerce review
datasets were used for **different, non-overlapping purposes**. They were
never merged — see [`07_system_architecture.md`](07_system_architecture.md)
for why that separation matters.

## Dataset 1 — sentiment & emotion classification

**Source:** Rashid et al. (2024), *A Comprehensive Dataset for Sentiment and
Emotion Classification from Bangladesh E-Commerce Reviews*, Data in Brief.
Daraz and Pickaboo reviews with sentiment, emotion, product-category,
rating, and source metadata.

| Audit item | Count |
|---|---|
| Raw records | 78,130 |
| Missing original text | 0 |
| Exact duplicates removed | 3,056 |
| **Final EDA-ready records** | **75,074** |
| Empty `text_ml` after dedup (emoji/symbol-only) | 243 |
| Product categories | 152 |

**Label distribution** (of 75,074 final records):

| Label type | Label | Count | % |
|---|---|---|---|
| Sentiment | Positive | 64,293 | 85.64% |
| Sentiment | Negative | 10,781 | 14.36% |
| Emotion | Happy | 44,293 | 59.00% |
| Emotion | Love | 20,000 | 26.64% |
| Emotion | Sadness | 6,494 | 8.65% |
| Emotion | Anger | 3,134 | 4.17% |
| Emotion | Fear | 1,153 | 1.54% |

Sentiment and emotion labels showed **complete polarity alignment**: every
Happy/Love review is labeled Positive, and every Sadness/Anger/Fear review
is labeled Negative. This reflects the annotation structure of the dataset,
not a causal or psychological relationship.

**Script-type distribution** (rule-based, from Bangla/Latin character
presence — descriptive only, never used as a predictive feature):

| Script type | Count | % |
|---|---|---|
| English/Banglish | 46,496 | 61.93% |
| Bangla | 25,439 | 33.89% |
| Mixed | 2,880 | 3.84% |
| Other | 259 | 0.34% |

**Modeling partitions** (after task-specific conflict handling — see
[`04_methodology.md`](04_methodology.md)), stratified 80/10/10 split with a
fixed seed of 42:

| Task | Training | Validation | Protected test | Total |
|---|---|---|---|---|
| Sentiment | 47,637 | 5,955 | 5,955 | 59,547 |
| Emotion | 46,527 | 5,817 | 5,817 | 58,161 |

## Dataset 2 — aspect-based sentiment annotations

**Source:** Shakil & Talukder (2025), *Bangla and Banglish E-Commerce
Reviews Dataset for Aspect-Based Sentiment Analysis*, Mendeley Data.
3,587 manually annotated Bangla/Banglish Daraz **electronics** reviews.
Used only for **descriptive** analysis — no aspect-extraction model was
trained on it.

| Analytical unit | Count | Use |
|---|---|---|
| Source review | 3,587 | Original annotated record, source-level coverage |
| Aspect observation (long format) | 5,399 | Aspect prevalence, aspect-sentiment distribution |
| Unique source–aspect pair | 5,391 | Pair-level reconciliation |
| Conflicting source–aspect pair | 8 | Retained as original labels; "Mixed" used only as a transparent pair-level summary |

**Aspect prevalence** (share of 5,399 observations):

| Aspect | Observations | Share |
|---|---|---|
| Product quality | 3,541 | 65.59% |
| Price | 969 | 17.95% |
| Delivery | 515 | 9.54% |
| Seller service | 229 | 4.24% |
| Packaging | 145 | 2.69% |

**Script-type distribution:** Bangla 56.26%, English/Banglish 31.81%, Mixed
11.93%, Other 0.00% — noticeably more Bangla-heavy than Dataset 1.

## Why the two datasets stay separate

Dataset 1 and Dataset 2 contain **different reviews**, use **different
annotation schemes**, and have **no shared row key**. The following
separation rules were maintained throughout the study (Sec. 3.3.3):

1. The datasets were never joined, pooled, or averaged.
2. Categories, aspects, and emotions were never transferred or mapped
   across datasets.
3. No joint category–aspect–emotion relationship was claimed.
4. Cross-dataset interpretation was limited to clearly separated
   descriptive findings, always reported with their own denominator.

## Getting the data

No raw review text is committed to this repository. See
[`data/README.md`](../data/README.md) for the dataset DOIs, download
instructions, and the directory layout expected by the preprocessing
pipeline in `src/emotion_aware_mining/`.
