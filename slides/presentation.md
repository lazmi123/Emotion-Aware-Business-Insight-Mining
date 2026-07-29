---
marp: true
theme: default
paginate: true
size: 16:9
style: |
  section { font-size: 26px; }
  h1 { color: #1565C0; }
  h2 { color: #0d3b66; }
  table { font-size: 20px; }
---

# Emotion-Aware Sentiment Classification & Aspect-Informed Business Insight Mining

Bangladeshi E-Commerce Reviews · BanglishBERT vs. Traditional Machine Learning

Abdullah Al Ifaque · Lazmi Mehedi Chowdhury · Tasnima Tabassum Bipasha · Ariyana Rubaiya Chowdhury
Department of CSE, Bangladesh University of Professionals — July 2026
Supervisor: Prof. Tahsina Farah Sanam (IAT, BUET)

---

## The problem

- A single Positive/Negative label can't tell you **what** customers discussed, **where** dissatisfaction concentrates, or **how** it's expressed.
- Bangladeshi reviews mix **Bangla, English, Banglish, mixed scripts, emojis** — hard for lexical models to normalize.
- Class imbalance (85.6% Positive, 59% Happy) hides poor minority-class performance behind strong accuracy.
- Two annotated evidence sources exist (sentiment/emotion vs. aspects) but have **no shared review key** — they cannot be safely merged.

---

## Research questions

| # | Question |
|---|---|
| RQ1 | Does BanglishBERT beat traditional ML on **sentiment**? |
| RQ2 | Does BanglishBERT beat traditional ML on **5-class emotion**? |
| RQ3 | How does **class-weighted training** affect minority-class recognition? |
| RQ4 | What **bounded business insight** can WHAT/WHERE/HOW evidence support? |

---

## Datasets

**Dataset 1** (Rashid et al., 2024) — 75,074 Daraz/Pickaboo reviews, 152 categories
→ binary sentiment + 5-class emotion + category metadata

**Dataset 2** (Shakil & Talukder, 2025) — 3,587 annotated Daraz electronics reviews
→ 5,399 aspect-sentiment observations across 5 aspects (product quality, price, delivery, packaging, seller service)

*Different reviews, different annotation schemes, no shared row key → analyzed in parallel, never merged.*

---

## Methodology at a glance

1. Structural audit → dedupe → dual text representation (`text_ml` / `text_transformer`)
2. Task-specific conflict removal → stratified **80/10/10** split, seed=42, zero leakage
3. **Traditional ML:** TF-IDF (1-2 grams, 50k features) → Naive Bayes / Logistic Regression / Linear SVM
4. **BanglishBERT:** `csebuetnlp/banglishbert`, 3 epochs, lr=2e-5 — **standard vs. class-weighted** loss
5. Validation-based selection (Macro-F1) → **one-time** protected-test evaluation
6. Error / confidence / subgroup analysis
7. WHAT-WHERE-HOW business-insight synthesis (parallel, bounded)

---

## RQ1 — Sentiment: BanglishBERT wins

![w:750 center](../results/figures/02_model_comparison_macro_f1.png)

**Macro-F1: 0.8871 (BanglishBERT) vs. 0.8220 (Linear SVM) → +0.0650**
Negative-class F1 improved from 0.7138 → 0.8160

---

## RQ2 — Emotion: harder, but still improved

![w:600 center](../results/figures/04_emotion_classwise_f1.png)

**Macro-F1: 0.5352 (BanglishBERT) vs. 0.4593 (Logistic Regression) → +0.0759**
Happy strongest (F1=0.73) · **Fear weakest (F1=0.22, n=110)**

---

## RQ3 — Class weighting: useful, not free

![w:800 center](../results/figures/05_class_weighting_effects.png)

- Sentiment: Negative recall ↑ (0.828→0.861), but false alerts ↑ (256→292)
- Emotion: Fear F1 ↑ dramatically (0.032→0.251), but accuracy ↓ (0.698→0.649)
- **Selected on validation Macro-F1** — a genuine trade-off, not a free win

---

## RQ4 — WHAT: Dataset 2 aspects

![w:800 center](../results/figures/06_aspect_sentiment_profile.png)

Product quality = broadest concern (3,541 obs) · Packaging = highest Negative rate (31.7%, n=145)

---

## RQ4 — WHERE: Dataset 1 categories

![w:800 center](../results/figures/07_category_negative_rate_top10.png)

Motorcycle Parts & Spares: highest **eligible** negative rate (28.5%, n≥100)

---

## RQ4 — HOW: negative-emotion expression

![w:550 center](../results/figures/08_dominant_emotion_status.png)

Sadness dominant in 55% of categories · Fear dominant in only 7%

---

## Business synthesis: 8 controlled themes

Every theme keeps its **numerator, denominator, support level, and explicit prohibited interpretation** — e.g.:

> T01 (broad aspect concern): *"Investigate Product quality broadly."*
> **Prohibited:** *"Do not claim Product quality was predominantly Negative or connect it to a Dataset 1 category."*

No row-level linkage · no pooled estimate · no causal claim · no deployment conclusion.

---

## Contributions

- **Empirical:** controlled BanglishBERT vs. traditional-ML comparison for sentiment + 5-class emotion on Bangladeshi e-commerce reviews
- **Methodological:** leakage-safe, validation-selected, protected-test pipeline (reference implementation in this repo)
- **Analytical:** class-wise, minority, error, confidence, and subgroup analysis beyond accuracy
- **Applied:** bounded WHAT-WHERE-HOW framework, 8 themes, 18 monitoring indicators, 4 (unexecuted) pilot designs

---

## Limitations & future work

- Single transformer, single split, no temporal/external validation
- Fear remains hard to classify (110 test examples)
- Dataset 1 ↔ Dataset 2 have no shared key — no category-aspect-emotion claim possible today
- **Future:** compare more pretrained models under the same protocol; build a linked dataset; calibrate confidence; human-reviewed offline pilots

---

# Thank you

Full thesis, reproducible code, dashboard, and results:
**github.com/&lt;this-repository&gt;**

Questions?
