import pandas as pd
import pytest

from emotion_aware_mining.data.splitting import (
    assert_no_text_overlap,
    remove_conflicting_groups,
    stratified_train_val_test_split,
)


def test_remove_conflicting_groups_drops_only_conflicting_text():
    df = pd.DataFrame(
        {
            "text": ["good", "good", "bad", "bad", "ok"],
            "label": ["Positive", "Positive", "Negative", "Positive", "Negative"],
        }
    )
    result = remove_conflicting_groups(df, text_col="text", label_col="label")
    # "good" is consistent (kept once), "bad" conflicts (dropped), "ok" is unique (kept)
    assert set(result["text"]) == {"good", "ok"}
    assert len(result) == 2


def test_stratified_split_sizes_and_disjointness():
    df = pd.DataFrame(
        {
            "text": [f"review {i}" for i in range(200)],
            "label": ["Positive"] * 150 + ["Negative"] * 50,
        }
    )
    train, validation, test = stratified_train_val_test_split(df, label_col="label")

    assert len(train) + len(validation) + len(test) == len(df)
    assert abs(len(train) - 160) <= 2  # ~80%
    assert abs(len(validation) - 20) <= 2  # ~10%
    assert abs(len(test) - 20) <= 2  # ~10%

    # class balance roughly preserved in each split
    for part in (train, validation, test):
        share_positive = (part["label"] == "Positive").mean()
        assert 0.6 < share_positive < 0.9


def test_assert_no_text_overlap_passes_on_disjoint_partitions():
    train = pd.DataFrame({"text": ["a", "b"]})
    validation = pd.DataFrame({"text": ["c"]})
    test = pd.DataFrame({"text": ["d"]})
    assert_no_text_overlap(train, validation, test, text_col="text")  # should not raise


def test_assert_no_text_overlap_raises_on_leakage():
    train = pd.DataFrame({"text": ["a", "b"]})
    validation = pd.DataFrame({"text": ["b"]})
    test = pd.DataFrame({"text": ["d"]})
    with pytest.raises(ValueError):
        assert_no_text_overlap(train, validation, test, text_col="text")
