"""Traditional machine-learning baselines (Sec. 3.9 / Table 3.9).

Implements the exact search space used in the thesis:

* Dummy (majority-class) classifier -- minimum-performance sanity check.
* Multinomial Naive Bayes, alpha in {0.1, 0.5, 1.0}, no class weighting.
* Logistic Regression, C in {0.5, 1.0, 2.0}, balanced class weights.
* Linear SVM, C in {0.5, 1.0, 2.0}, balanced class weights.

Model selection always uses validation Macro-F1 (Sec. 3.9.6); the protected
test set is only touched once, by the caller, after a configuration has
been frozen.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from emotion_aware_mining.config import RANDOM_SEED, TRADITIONAL_SEARCH_SPACE


@dataclass
class CandidateResult:
    model_name: str
    params: dict[str, Any]
    estimator: Any
    validation_macro_f1: float


def _best_by_validation_macro_f1(candidates: Iterable[CandidateResult]) -> CandidateResult:
    return max(candidates, key=lambda c: c.validation_macro_f1)


def fit_dummy_baseline(x_train, y_train, x_validation, y_validation) -> CandidateResult:
    clf = DummyClassifier(strategy="most_frequent", random_state=RANDOM_SEED)
    clf.fit(x_train, y_train)
    preds = clf.predict(x_validation)
    return CandidateResult(
        model_name="DummyClassifier",
        params={"strategy": "most_frequent"},
        estimator=clf,
        validation_macro_f1=f1_score(y_validation, preds, average="macro"),
    )


def select_naive_bayes(x_train, y_train, x_validation, y_validation) -> CandidateResult:
    candidates = []
    for alpha in TRADITIONAL_SEARCH_SPACE.naive_bayes_alpha:
        clf = MultinomialNB(alpha=alpha)
        clf.fit(x_train, y_train)
        preds = clf.predict(x_validation)
        candidates.append(
            CandidateResult(
                model_name="MultinomialNB",
                params={"alpha": alpha},
                estimator=clf,
                validation_macro_f1=f1_score(y_validation, preds, average="macro"),
            )
        )
    return _best_by_validation_macro_f1(candidates)


def select_logistic_regression(x_train, y_train, x_validation, y_validation, task: str) -> CandidateResult:
    """`task` is "sentiment" (liblinear, binary) or "emotion" (one-vs-rest)."""

    max_iter = (
        TRADITIONAL_SEARCH_SPACE.logistic_regression_sentiment_max_iter
        if task == "sentiment"
        else TRADITIONAL_SEARCH_SPACE.logistic_regression_emotion_max_iter
    )
    candidates = []
    for c_value in TRADITIONAL_SEARCH_SPACE.logistic_regression_C:
        if task == "sentiment":
            clf = LogisticRegression(
                C=c_value,
                class_weight="balanced",
                solver="liblinear",
                max_iter=max_iter,
                random_state=RANDOM_SEED,
            )
        else:
            clf = LogisticRegression(
                C=c_value,
                class_weight="balanced",
                multi_class="ovr",
                solver="liblinear",
                max_iter=max_iter,
                random_state=RANDOM_SEED,
            )
        clf.fit(x_train, y_train)
        preds = clf.predict(x_validation)
        candidates.append(
            CandidateResult(
                model_name="LogisticRegression",
                params={"C": c_value, "task": task},
                estimator=clf,
                validation_macro_f1=f1_score(y_validation, preds, average="macro"),
            )
        )
    return _best_by_validation_macro_f1(candidates)


def select_linear_svm(x_train, y_train, x_validation, y_validation) -> CandidateResult:
    candidates = []
    for c_value in TRADITIONAL_SEARCH_SPACE.linear_svm_C:
        clf = LinearSVC(
            C=c_value,
            class_weight="balanced",
            max_iter=TRADITIONAL_SEARCH_SPACE.linear_svm_max_iter,
            random_state=RANDOM_SEED,
        )
        clf.fit(x_train, y_train)
        preds = clf.predict(x_validation)
        candidates.append(
            CandidateResult(
                model_name="LinearSVC",
                params={"C": c_value},
                estimator=clf,
                validation_macro_f1=f1_score(y_validation, preds, average="macro"),
            )
        )
    return _best_by_validation_macro_f1(candidates)


def run_traditional_baseline_search(x_train, y_train, x_validation, y_validation, task: str) -> CandidateResult:
    """Runs the full Table 3.9 search space and returns the validation-best model.

    `task` must be "sentiment" or "emotion".
    """

    if task not in {"sentiment", "emotion"}:
        raise ValueError("task must be 'sentiment' or 'emotion'")

    candidates = [
        select_naive_bayes(x_train, y_train, x_validation, y_validation),
        select_logistic_regression(x_train, y_train, x_validation, y_validation, task=task),
        select_linear_svm(x_train, y_train, x_validation, y_validation),
    ]
    return _best_by_validation_macro_f1(candidates)
