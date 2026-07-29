# Thesis Abstract

> **Emotion-Aware Sentiment Classification and Aspect-Informed Business
> Insight Mining from Bangladeshi E-Commerce Reviews: A Comparison of
> BanglishBERT and Traditional Machine Learning**
>
> Abdullah Al Ifaque · Lazmi Mehedi Chowdhury · Tasnima Tabassum Bipasha ·
> Ariyana Rubaiya Chowdhury
> Department of Computer Science and Engineering, Bangladesh University of
> Professionals (BUP) — July 2026
> Supervisor: Tahsina Farah Sanam, Professor, Institute of Appropriate
> Technology, Bangladesh University of Engineering and Technology

This study develops an emotion-aware sentiment classification and
aspect-informed business insight framework for Bangladeshi e-commerce
reviews. Two independent datasets were used: **Dataset 1** for binary
sentiment and five-class emotion classification, and **Dataset 2** for
descriptive aspect–sentiment analysis. TF-IDF-based Naive Bayes, Logistic
Regression, and Linear SVM models were compared with standard and
class-weighted **BanglishBERT**.

On the protected test sets, weighted BanglishBERT achieved **Macro-F1
scores of 0.8871 for sentiment and 0.5352 for emotion**, outperforming the
selected traditional baselines of 0.8220 and 0.4593. Business evidence was
organized through a controlled **WHAT–WHERE–HOW** framework covering
aspects, product categories, and negative-emotion patterns.

The findings demonstrate the value of contextual modelling while
highlighting class imbalance, emotion ambiguity, cross-dataset separation,
and the need for human-reviewed decision support.

**Keywords:** BanglishBERT; Bangla natural language processing; sentiment
classification; emotion classification; e-commerce reviews; traditional
machine learning; class-weighted learning; aspect-informed business
insight mining.

---

## At a glance

| | |
|---|---|
| **Datasets** | Dataset 1: 75,074 Daraz/Pickaboo reviews, 152 categories · Dataset 2: 3,587 annotated Daraz electronics reviews, 5 aspects |
| **Tasks** | Binary sentiment (Positive/Negative) · Five-class emotion (Happy/Love/Sadness/Anger/Fear) |
| **Models compared** | Multinomial Naive Bayes, Logistic Regression, Linear SVM vs. standard & class-weighted BanglishBERT (`csebuetnlp/banglishbert`) |
| **Best sentiment result** | Macro-F1 **0.8871** (weighted BanglishBERT) vs. **0.8220** (Linear SVM), gain **+0.0650** |
| **Best emotion result** | Macro-F1 **0.5352** (weighted BanglishBERT) vs. **0.4593** (Logistic Regression), gain **+0.0759** |
| **Business framework** | WHAT (Dataset 2 aspects) · WHERE (Dataset 1 categories) · HOW (Dataset 1 negative emotions) → 8 controlled themes |

The full text of the thesis is available in [`paper/`](../paper), and the
complete numeric results are reproduced in
[`results/tables/`](../results/tables) and visualized in
[`results/figures/`](../results/figures) and the
[interactive dashboard](../dashboard).
