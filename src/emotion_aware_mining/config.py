"""Central configuration constants mirroring Tables 3.8-3.10 of the thesis.

Keeping every hyperparameter in one module makes the standard-vs-weighted
and traditional-vs-transformer comparisons auditable: any experiment can be
reproduced (or intentionally varied) by changing exactly one value here.
"""

from __future__ import annotations

from dataclasses import dataclass

RANDOM_SEED = 42

SENTIMENT_LABELS = ["Negative", "Positive"]
EMOTION_LABELS = ["Anger", "Fear", "Happy", "Love", "Sadness"]
NEGATIVE_EMOTIONS = ["Anger", "Sadness", "Fear"]

# Fixed, stratified 80/10/10 split reused by every model family (Sec. 3.6.2).
TRAIN_FRACTION = 0.80
VALIDATION_FRACTION = 0.10
TEST_FRACTION = 0.10


@dataclass(frozen=True)
class TfidfConfig:
    """Table 3.8: TF-IDF feature-extraction configuration."""

    analyzer: str = "word"
    ngram_range: tuple[int, int] = (1, 2)
    min_df: int = 2
    max_df: float = 0.98
    max_features: int = 50_000
    sublinear_tf: bool = True
    dtype: str = "float32"


@dataclass(frozen=True)
class TraditionalSearchSpace:
    """Table 3.9: complete traditional machine-learning search space."""

    naive_bayes_alpha: tuple[float, ...] = (0.1, 0.5, 1.0)
    logistic_regression_C: tuple[float, ...] = (0.5, 1.0, 2.0)
    linear_svm_C: tuple[float, ...] = (0.5, 1.0, 2.0)
    logistic_regression_sentiment_max_iter: int = 2_000
    logistic_regression_emotion_max_iter: int = 3_000
    linear_svm_max_iter: int = 5_000


@dataclass(frozen=True)
class BanglishBertConfig:
    """Table 3.10: BanglishBERT model and training configuration."""

    model_name: str = "csebuetnlp/banglishbert"
    model_revision: str = "88f2777acd65160b2a6c07e5ffef2d232daadf87"
    normalizer_revision: str = "d405944dde5ceeacb7c2fd3245ae2a9dea5f35c9"
    max_sequence_length: int = 160
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.10
    train_batch_size: int = 16
    eval_batch_size: int = 32
    num_train_epochs: int = 3
    fp16: bool = True
    seed: int = RANDOM_SEED


@dataclass(frozen=True)
class BusinessInsightConfig:
    """Thresholds used by the WHAT-WHERE-HOW synthesis (Sec. 3.15, 4.9-4.11)."""

    min_category_reviews_for_rate: int = 100  # eligible within-category negative rate
    min_negative_reviews_for_emotion_share: int = 30  # supported within-category emotion share
    total_dataset2_aspect_observations: int = 5_399


TFIDF_CONFIG = TfidfConfig()
TRADITIONAL_SEARCH_SPACE = TraditionalSearchSpace()
BANGLISHBERT_CONFIG = BanglishBertConfig()
BUSINESS_INSIGHT_CONFIG = BusinessInsightConfig()
