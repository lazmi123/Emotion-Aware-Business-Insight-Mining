"""Leakage-safe, task-specific dataset construction (Sec. 3.6 / Table 3.7).

Sentiment and emotion are split independently so that a repeated review
which is label-consistent for one task but conflicting for the other is
handled correctly per task, and so that class-imbalance handling for one
task never influences the other.
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from emotion_aware_mining.config import RANDOM_SEED, TEST_FRACTION, VALIDATION_FRACTION


def remove_conflicting_groups(df: pd.DataFrame, text_col: str, label_col: str) -> pd.DataFrame:
    """Drops repeated-text groups with more than one distinct label for `label_col`.

    Mirrors Equation 3.8: a group is retained only when |Y_j| == 1.
    """

    consistent = df.groupby(text_col)[label_col].transform("nunique") == 1
    return df.loc[consistent].drop_duplicates(subset=[text_col]).reset_index(drop=True)


def stratified_train_val_test_split(
    df: pd.DataFrame,
    label_col: str,
    random_state: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fixed 80/10/10 stratified split (Sec. 3.6.2), seed=42 by default.

    Returns (train, validation, test) DataFrames with disjoint indices.
    """

    train, holdout = train_test_split(
        df,
        test_size=(VALIDATION_FRACTION + TEST_FRACTION),
        stratify=df[label_col],
        random_state=random_state,
    )
    relative_test_size = TEST_FRACTION / (VALIDATION_FRACTION + TEST_FRACTION)
    validation, test = train_test_split(
        holdout,
        test_size=relative_test_size,
        stratify=holdout[label_col],
        random_state=random_state,
    )
    return (
        train.reset_index(drop=True),
        validation.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def assert_no_text_overlap(
    train: pd.DataFrame, validation: pd.DataFrame, test: pd.DataFrame, text_col: str
) -> None:
    """Cross-partition leakage audit (Table 3.6). Raises if any overlap is found."""

    train_texts = set(train[text_col])
    val_texts = set(validation[text_col])
    test_texts = set(test[text_col])

    overlaps = {
        "train-validation": train_texts & val_texts,
        "train-test": train_texts & test_texts,
        "validation-test": val_texts & test_texts,
    }
    leaking = {name: len(rows) for name, rows in overlaps.items() if rows}
    if leaking:
        raise ValueError(f"Text leakage detected across partitions: {leaking}")
