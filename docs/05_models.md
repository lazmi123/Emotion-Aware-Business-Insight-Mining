# Models Used

## Traditional machine learning (TF-IDF features)

| Model | Role | scikit-learn class |
|---|---|---|
| Dummy (majority class) | Minimum-performance sanity check | `DummyClassifier` |
| Multinomial Naive Bayes | Fast, sparse-count baseline | `MultinomialNB` |
| Logistic Regression | Linear, balanced-weight baseline | `LogisticRegression` |
| **Linear SVM** | **Selected sentiment baseline** | `LinearSVC` |
| **Logistic Regression** | **Selected emotion baseline** | `LogisticRegression` (one-vs-rest) |

All traditional models consume `text_ml` (TF-IDF, unigrams+bigrams, 50k
features, `min_df=2`, `max_df=0.98`, `sublinear_tf=True`). Logistic
Regression and Linear SVM use `class_weight="balanced"`; Naive Bayes does
not support class weighting and was included to establish a fast,
unweighted reference point. See
[`04_methodology.md`](04_methodology.md#4-traditional-machine-learning-baselines-sec-39)
for the full hyperparameter search space.

## Transformer model

**BanglishBERT** (`csebuetnlp/banglishbert`) — a pretrained bilingual
Bangla-English BERT model introduced by Bhattacharjee et al. (2022)
alongside BanglaBERT, trained on large Bangla and Bangla-English corpora
and evaluated on the Bangla Language Understanding Benchmark (BLUB). It was
selected — not developed — for this thesis because Bangladeshi e-commerce
reviews mix Bangla, English, Banglish, and code-mixed expressions that a
bilingual contextual model is well positioned to represent.

Two independent fine-tuning runs were produced per task:

- **Standard** cross-entropy (every example weighted equally).
- **Class-weighted** cross-entropy (training-only inverse-frequency
  weights, emphasizing Negative sentiment and the Anger/Sadness/Fear
  emotions).

Both runs share the identical pretrained checkpoint, tokenizer, text
representation (`text_transformer`), hyperparameters, and random seed — the
loss function is the only intentional difference, isolating the effect of
class weighting (RQ3). See
[`04_methodology.md`](04_methodology.md#5-banglishbert-fine-tuning-sec-310311)
for the full training configuration (Table 3.10).

## Selected configurations (frozen before protected-test evaluation)

| Task | Model family | Selected configuration | Selection metric (validation) |
|---|---|---|---|
| Sentiment | Traditional | Linear SVM, C=0.5, balanced | Macro-F1 = 0.8062 |
| Sentiment | Transformer | **Class-weighted BanglishBERT** | Macro-F1 = 0.8787 |
| Emotion | Traditional | Logistic Regression, C=2.0, balanced, one-vs-rest | Macro-F1 = 0.4713 |
| Emotion | Transformer | **Class-weighted BanglishBERT** | Macro-F1 = 0.5462 |

For both tasks, the **class-weighted** BanglishBERT configuration was
selected over the standard configuration, and BanglishBERT was selected
over the best traditional baseline — both decisions made purely from
validation evidence, before the protected test set was ever accessed. See
[`06_results.md`](06_results.md) for the protected-test outcomes of these
selections.

## Why not other transformers?

The study scope (Sec. 1.7) explicitly excludes designing a new transformer
architecture or comparing additional pretrained transformer models —
BanglishBERT was evaluated as an existing research instrument in a new
applied setting (Bangladeshi e-commerce sentiment/emotion), not benchmarked
against alternatives such as mBERT, XLM-R, or BanglaBERT. Comparing
BanglishBERT against other pretrained models under the same fixed-partition
protocol is listed as future work
([`08_limitations_and_future_work.md`](08_limitations_and_future_work.md)).

## Reference implementation

| Component | File |
|---|---|
| Hyperparameter configs | [`src/emotion_aware_mining/config.py`](../src/emotion_aware_mining/config.py) |
| TF-IDF feature extraction | [`src/emotion_aware_mining/features/tfidf.py`](../src/emotion_aware_mining/features/tfidf.py) |
| Traditional baseline search | [`src/emotion_aware_mining/models/traditional_baselines.py`](../src/emotion_aware_mining/models/traditional_baselines.py) |
| BanglishBERT fine-tuning | [`src/emotion_aware_mining/models/banglishbert.py`](../src/emotion_aware_mining/models/banglishbert.py) |
| CLI entry points | [`src/emotion_aware_mining/pipeline/`](../src/emotion_aware_mining/pipeline) |
