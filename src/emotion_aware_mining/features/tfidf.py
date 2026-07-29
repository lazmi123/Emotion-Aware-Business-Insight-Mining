"""TF-IDF feature extraction (Sec. 3.9.2 / Table 3.8).

The vectorizer is always fitted on the training partition only; validation
and protected-test text is transformed with the frozen vocabulary and idf
weights, preventing any information leak from later partitions.
"""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from emotion_aware_mining.config import TFIDF_CONFIG, TfidfConfig


def build_tfidf_vectorizer(config: TfidfConfig = TFIDF_CONFIG) -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer=config.analyzer,
        ngram_range=config.ngram_range,
        min_df=config.min_df,
        max_df=config.max_df,
        max_features=config.max_features,
        sublinear_tf=config.sublinear_tf,
        dtype=np.float32,
    )


def fit_transform_partitions(
    train_texts: list[str],
    validation_texts: list[str],
    test_texts: list[str],
    config: TfidfConfig = TFIDF_CONFIG,
):
    """Fits on `train_texts` only, transforms all three partitions.

    Returns (vectorizer, X_train, X_validation, X_test).
    """

    vectorizer = build_tfidf_vectorizer(config)
    x_train = vectorizer.fit_transform(train_texts)
    x_validation = vectorizer.transform(validation_texts)
    x_test = vectorizer.transform(test_texts)
    return vectorizer, x_train, x_validation, x_test
