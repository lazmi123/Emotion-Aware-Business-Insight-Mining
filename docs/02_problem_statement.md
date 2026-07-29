# Problem Statement

## The gap: polarity alone is not enough

Online reviews contain valuable customer evidence, but their volume,
linguistic variation, and unstructured form make them difficult to analyze
consistently. Most sentiment systems reduce reviews to broad polarity
labels. Although useful, polarity alone cannot identify the issue being
discussed or distinguish *how* dissatisfaction is expressed. Two Negative
reviews may reflect Anger about late delivery, Sadness over poor quality,
or Fear concerning product authenticity — a single Negative/Positive label
erases that distinction.

Emotion classification can add this detail, but Bangla emotion studies
show that closely related and less-frequent emotions (Anger, Sadness,
Fear) remain difficult to distinguish. This problem is intensified by the
**Bangla, English, Banglish, mixed-script, emoji-rich, and informal**
language found in Bangladeshi e-commerce reviews.

## Class imbalance hides minority-class failure

Positive, Happy, and Love reviews are far more frequent than Negative,
Anger, Sadness, and Fear in Dataset 1 (85.6% Positive vs. 14.4% Negative;
Happy+Love make up 85.6% of emotion labels while Fear is only 1.5%).
Accuracy can therefore appear strong even when a model performs poorly on
the less frequent but business-critical classes. Reliable evaluation must
include Macro-F1, balanced accuracy, class-wise performance, minority-class
measures, confusion patterns, and error analysis — not accuracy alone.

## Classification alone cannot answer *what*, *where*, or *how*

A sentiment or emotion label does not show **what** business aspect a
customer discussed, **where** (in which product category) dissatisfaction
is concentrated, or **how** it is emotionally expressed. Dataset 2 provides
separately annotated aspect-sentiment evidence, while Dataset 1 provides
review-level category and emotion evidence. Because the two datasets
contain **different records with no shared identifier**, they cannot
support a direct category–aspect–emotion relationship — any framework that
tries to answer all three questions must keep that boundary explicit
rather than silently merging or pooling the evidence.

## What this thesis does (and deliberately does not do)

This thesis compares traditional machine learning with BanglishBERT for
separate sentiment and emotion tasks, and interprets the findings alongside
independent aspect, category, and negative-emotion evidence through a
bounded **WHAT–WHERE–HOW** framework. The resulting framework is intended
for **reproducible analysis and bounded decision support** — it explicitly
does not:

- Train a new aspect-extraction or joint ABSA model;
- Merge Dataset 1 and Dataset 2 at the review level;
- Establish causal relationships between aspects, categories, and
  emotions;
- Develop a real-time platform, live monitoring system, or automated
  recommendation engine;
- Measure financial or operational impact; or
- Make psychological or deployment-readiness claims.

## Research questions

| # | Question |
|---|---|
| **RQ1** | How effectively does BanglishBERT classify sentiment in Bangladeshi e-commerce reviews compared with traditional machine-learning baselines? |
| **RQ2** | How effectively does BanglishBERT classify the five emotion classes — Happy, Love, Sadness, Anger, and Fear — compared with traditional machine-learning baselines? |
| **RQ3** | How does class-weighted BanglishBERT training affect minority-class recognition, particularly Negative sentiment and the Anger, Sadness, and Fear emotions? |
| **RQ4** | What bounded business insights can be derived from sentiment, emotion, product-category, and separately annotated aspect patterns? |

See [`06_results.md`](06_results.md) for how each question was answered,
and [`08_limitations_and_future_work.md`](08_limitations_and_future_work.md)
for the boundaries that keep those answers honest.
