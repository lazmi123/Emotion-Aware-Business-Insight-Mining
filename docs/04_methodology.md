# Methodology

Full detail: Chapter 3 of the [thesis PDF](../paper). This document
summarizes the pipeline and links each step to its implementation in
[`src/emotion_aware_mining/`](../src/emotion_aware_mining).

## Overview

A controlled, comparative, experimental design was used: fixed data
partitions, validation-based model selection, and **one-time** protected
test evaluation. Two components were kept explicitly separate:

1. **Classification evaluation** — traditional ML vs. BanglishBERT for
   binary sentiment and five-class emotion, on Dataset 1.
2. **Descriptive evidence synthesis** — the WHAT–WHERE–HOW business
   framework, drawing on Dataset 1 (categories, emotions) and Dataset 2
   (aspects) in parallel.

```
Raw datasets → Schema/structural audit → Dual text preprocessing
    → Task-specific conflict & duplicate handling → Stratified 80/10/10 split
    → Leakage verification (frozen, reused by every model family)
    → [Traditional ML: TF-IDF → NB / LR / Linear SVM]
    → [BanglishBERT: standard vs. class-weighted fine-tuning]
    → Validation-based model & configuration selection
    → One-time protected-test evaluation
    → Error / confidence / subgroup analysis
    → WHAT-WHERE-HOW business-insight synthesis (parallel, unmerged)
```

See [`07_system_architecture.md`](07_system_architecture.md) for the full
diagram.

## 1. Data audit and cleaning (Sec. 3.4)

- Schema, missing-text, and exact-duplicate checks per dataset
  (`src/emotion_aware_mining/data/schema_audit.py`).
- Dataset 1: 78,130 → 75,074 records after removing 3,056 exact duplicates.
- Repeated-text label conflicts were audited **separately per task**: 134
  sentiment-conflict groups (4,171 rows) and 1,520 emotion-conflict groups
  (14,762 rows). Conflicting groups were removed only from the task they
  affected — a review can be valid for sentiment while conflicting for
  emotion.
- Script type (Bangla / English-Banglish / Mixed / Other) was assigned by a
  simple character-presence rule (Eq. 3.7) for **descriptive use only**,
  never as a model feature.

## 2. Dual text-representation strategy (Sec. 3.5)

| Representation | Used by | Processing |
|---|---|---|
| `text_ml` | TF-IDF traditional models | Stronger normalization: lowercased, URLs/handles/punctuation/emoji stripped |
| `text_transformer` | BanglishBERT | Light normalization only: Unicode NFC, whitespace collapse — casing, punctuation, emoji, and code-mixing preserved |

Implementation: `src/emotion_aware_mining/data/preprocessing.py`. Excessive
cleaning was deliberately avoided for the transformer text because
BanglishBERT can use punctuation, emojis, and mixed scripts as signal that
a bag-of-words model cannot.

## 3. Duplicate & leakage control (Sec. 3.6)

- Task-specific conflict removal keeps only text groups whose label is
  unanimous (Eq. 3.8): `src/emotion_aware_mining/data/splitting.py::remove_conflicting_groups`.
- Fixed **80% train / 10% validation / 10% test** stratified split, seed=42,
  reused identically by traditional models and BanglishBERT
  (`stratified_train_val_test_split`).
- Cross-partition text-overlap audit confirmed **zero** leakage between
  train/validation/test for both tasks (`assert_no_text_overlap`).
- TF-IDF vectorizers are fit on the training partition only; BanglishBERT
  class weights are computed from training labels only. The protected test
  set is touched exactly once, after model selection is frozen.

## 4. Traditional machine-learning baselines (Sec. 3.9)

Implementation: `src/emotion_aware_mining/features/tfidf.py`,
`src/emotion_aware_mining/models/traditional_baselines.py`.

**TF-IDF configuration (Table 3.8):**

| Parameter | Value |
|---|---|
| Analyzer | word |
| N-gram range | (1, 2) — unigrams + bigrams |
| min_df / max_df | 2 / 0.98 |
| max_features | 50,000 |
| sublinear_tf | enabled |
| dtype | float32 |
| Fitting source | training partition only |

**Model search space (Table 3.9):**

| Model | Parameter | Values tested | Class weight | Max iter |
|---|---|---|---|---|
| Multinomial Naive Bayes | α | 0.1, 0.5, 1.0 | none | — |
| Logistic Regression (sentiment) | C | 0.5, 1.0, 2.0 | balanced | 2,000 (liblinear) |
| Logistic Regression (emotion) | C | 0.5, 1.0, 2.0 | balanced | 3,000 (one-vs-rest) |
| Linear SVM | C | 0.5, 1.0, 2.0 | balanced | 5,000 |

A majority-class `DummyClassifier` was always run as the minimum-performance
sanity check. Selection uses **validation Macro-F1** (Sec. 3.9.6); the
winning configuration is frozen before the protected test set is touched.

## 5. BanglishBERT fine-tuning (Sec. 3.10–3.11)

Implementation: `src/emotion_aware_mining/models/banglishbert.py`.

| Configuration | Sentiment | Emotion |
|---|---|---|
| Model | `csebuetnlp/banglishbert` (revision `88f2777a...`) | same |
| Tokenizer | `BertTokenizer`, max length 160, dynamic padding | same |
| Output labels | 2 | 5 |
| Optimizer | AdamW, lr=2e-5, weight decay 0.01 | same |
| LR schedule | Linear, 10% warm-up | same |
| Batch size | 16 train / 32 eval | same |
| Epochs | 3 | same |
| Precision | FP16 | same |
| Checkpoint selection | Validation Macro-F1 | same |
| Seed | 42 | same |

**Standard vs. class-weighted loss** (Sec. 3.11, Eq. 3.11–3.12): both
configurations share every hyperparameter, checkpoint, tokenizer, and seed
— the loss function is the *only* intended difference, isolating the
effect of class weighting:

```
Standard:        L_i     = -Σ_k y_ik · log(p_ik)
Class-weighted:  L_i^(w) = -Σ_k w_k · y_ik · log(p_ik)
```

where `w_k` is computed **only from training-label frequencies**
(`compute_class_weights`). Neither configuration is assumed better a
priori — selection is based on validation Macro-F1, with attention to
Negative-class recall/F1 (sentiment) and Anger/Sadness/Fear F1 (emotion).

Computational environment (Sec. 3.10.3): Kaggle, 1× NVIDIA Tesla T4 GPU,
CUDA 12.8, Python 3.12.13, PyTorch 2.10.0, Transformers 5.0.0, Datasets
5.0.0, Accelerate 1.13.0, Tokenizers 0.22.2.

## 6. Model-selection and protected-test protocol (Sec. 3.12)

Every experiment follows the same frozen protocol
(`docs/07_system_architecture.md` has the diagram):

1. Fit candidate models/configurations on the training partition only.
2. Compare candidates on the validation partition using Macro-F1 and
   class-wise / minority-class results.
3. Select, verify, and **freeze** one configuration per model family.
4. Evaluate the frozen configuration **once** on the protected test set.
5. Save predictions, metrics, confusion matrices, and evidence artifacts.
   No further tuning or reselection after test results are observed.

## 7. Evaluation metrics (Sec. 3.13–3.14)

Implementation: `src/emotion_aware_mining/evaluation/metrics.py`.

- **Overall:** accuracy, balanced accuracy, Macro-F1 (primary selection
  metric), Weighted-F1, macro precision/recall.
- **Class-wise:** precision/recall/F1/support per label
  (`classwise_report`), with special attention to the Negative class
  (sentiment) and Anger/Sadness/Fear + their mean F1 (`minority_emotion_mean_f1`).
- **Confusion analysis:** full matrix (`build_confusion_matrix`) and
  ranked directional confusions (`directional_confusions`), e.g. "Happy
  predicted as Love in 880 cases."
- **Error & confidence analysis:** missed-Negative vs. false-complaint-alert
  split for sentiment; Happy/Love and Anger/Sadness confusion for emotion;
  confidence compared between correct and incorrect predictions
  (`error_summary`, `confidence_gap`).
- **Subgroup analysis:** performance broken down by script type, review
  length, source platform, and product category, always reported with its
  supporting sample size.

## 8. WHAT–WHERE–HOW business-insight synthesis (Sec. 3.15–3.16)

Implementation: `src/emotion_aware_mining/evaluation/business_insight.py`.

| Layer | Source | Question answered | Key functions |
|---|---|---|---|
| **WHAT** | Dataset 2 aspects | What do customers discuss, and with what sentiment? | `aspect_prevalence`, `aspect_sentiment_distribution` |
| **WHERE** | Dataset 1 categories | Where is Negative-review burden concentrated (volume vs. rate)? | `category_negative_volume_and_rate` |
| **HOW** | Dataset 1 negative emotions | How is dissatisfaction expressed (Anger/Sadness/Fear)? | `negative_emotion_totals`, `category_contribution_to_emotion_volume`, `within_category_emotion_share`, `dominant_negative_emotion_per_category` |

Eligibility thresholds mirror the thesis exactly
(`src/emotion_aware_mining/config.py::BusinessInsightConfig`): a category
needs ≥100 total reviews to support a negative-*rate* comparison, and ≥30
Negative reviews to support a within-category emotion-*share* comparison.
Findings below these thresholds are retained but flagged, never dropped.

## 9. Ethical and interpretive safeguards (Sec. 3.17)

- Publicly available secondary datasets only, used under their stated
  academic-use terms; no new reviews were collected and no attempt was made
  to identify reviewers.
- Accuracy was never used alone as a selection criterion, to avoid hiding
  poor minority-class recognition behind strong majority-class scores.
- Every business-evidence finding is reported with its supporting
  denominator, and low-support findings are explicitly flagged rather than
  silently included or excluded.
