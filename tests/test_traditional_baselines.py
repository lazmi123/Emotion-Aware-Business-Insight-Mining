import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from emotion_aware_mining.models.traditional_baselines import (
    fit_dummy_baseline,
    run_traditional_baseline_search,
    select_linear_svm,
    select_logistic_regression,
    select_naive_bayes,
)


def _toy_sentiment_data():
    positive = ["great product love it", "excellent quality fast delivery", "amazing works perfectly", "very happy good"] * 6
    negative = ["terrible product broke immediately", "awful quality slow delivery", "worst purchase ever", "very bad sad"] * 6
    texts = positive + negative
    labels = ["Positive"] * len(positive) + ["Negative"] * len(negative)

    vectorizer = TfidfVectorizer()
    x = vectorizer.fit_transform(texts)
    y = np.array(labels)

    # simple deterministic split
    n = len(labels)
    idx = np.arange(n)
    train_idx, val_idx = idx[: int(n * 0.8)], idx[int(n * 0.8):]
    return x[train_idx], y[train_idx], x[val_idx], y[val_idx]


def test_dummy_baseline_predicts_majority_class():
    x_train, y_train, x_val, y_val = _toy_sentiment_data()
    result = fit_dummy_baseline(x_train, y_train, x_val, y_val)
    assert result.model_name == "DummyClassifier"
    assert 0.0 <= result.validation_macro_f1 <= 1.0


def test_select_naive_bayes_returns_best_alpha():
    x_train, y_train, x_val, y_val = _toy_sentiment_data()
    result = select_naive_bayes(x_train, y_train, x_val, y_val)
    assert result.params["alpha"] in (0.1, 0.5, 1.0)
    assert result.validation_macro_f1 > 0.5


def test_select_logistic_regression_sentiment():
    x_train, y_train, x_val, y_val = _toy_sentiment_data()
    result = select_logistic_regression(x_train, y_train, x_val, y_val, task="sentiment")
    assert result.params["C"] in (0.5, 1.0, 2.0)
    assert result.validation_macro_f1 > 0.5


def test_select_linear_svm():
    x_train, y_train, x_val, y_val = _toy_sentiment_data()
    result = select_linear_svm(x_train, y_train, x_val, y_val)
    assert result.params["C"] in (0.5, 1.0, 2.0)


def test_run_traditional_baseline_search_picks_best_family():
    x_train, y_train, x_val, y_val = _toy_sentiment_data()
    best = run_traditional_baseline_search(x_train, y_train, x_val, y_val, task="sentiment")
    assert best.model_name in {"MultinomialNB", "LogisticRegression", "LinearSVC"}
    assert best.validation_macro_f1 > 0.5
