import pandas as pd
import pytest

from emotion_aware_mining.evaluation.business_insight import (
    aspect_prevalence,
    aspect_sentiment_distribution,
    category_contribution_to_emotion_volume,
    category_negative_volume_and_rate,
    dominant_negative_emotion_per_category,
    negative_emotion_totals,
    within_category_emotion_share,
)


@pytest.fixture
def aspect_observations() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "aspect": ["Product quality"] * 6 + ["Price"] * 2 + ["Delivery"] * 2,
            "sentiment": ["Positive", "Positive", "Positive", "Negative", "Negative", "Neutral",
                          "Positive", "Negative", "Positive", "Positive"],
        }
    )


@pytest.fixture
def dataset1_reviews() -> pd.DataFrame:
    rows = []
    # Category A: 120 reviews, 30 negative (25% rate) -> eligible (>=100)
    rows += [{"product_category": "A", "sentiment": "Positive"} for _ in range(90)]
    rows += [{"product_category": "A", "sentiment": "Negative", "emotion": "Sadness"} for _ in range(20)]
    rows += [{"product_category": "A", "sentiment": "Negative", "emotion": "Anger"} for _ in range(10)]
    # Category B: 40 reviews, 10 negative (25% rate) -> not eligible (<100)
    rows += [{"product_category": "B", "sentiment": "Positive"} for _ in range(30)]
    rows += [{"product_category": "B", "sentiment": "Negative", "emotion": "Fear"} for _ in range(10)]
    return pd.DataFrame(rows)


def test_aspect_prevalence_sums_to_100(aspect_observations):
    result = aspect_prevalence(aspect_observations)
    assert result["observations"].sum() == len(aspect_observations)
    assert pytest.approx(result["prevalence_pct"].sum(), abs=0.01) == 100.0


def test_aspect_sentiment_distribution_denominator_matches_group_size(aspect_observations):
    result = aspect_sentiment_distribution(aspect_observations)
    quality_row = result[result["aspect"] == "Product quality"].iloc[0]
    assert quality_row["denominator"] == 6


def test_category_negative_volume_and_rate_flags_eligibility(dataset1_reviews):
    result = category_negative_volume_and_rate(dataset1_reviews, min_reviews_for_rate=100)
    result = result.set_index("product_category")
    assert result.loc["A", "total_reviews"] == 120
    assert result.loc["A", "negative_reviews"] == 30
    assert result.loc["A", "negative_rate_pct"] == 25.0
    assert bool(result.loc["A", "rate_eligible"]) is True
    assert bool(result.loc["B", "rate_eligible"]) is False


def test_negative_emotion_totals_reindexed_to_three_emotions(dataset1_reviews):
    negative = dataset1_reviews[dataset1_reviews["sentiment"] == "Negative"]
    totals = negative_emotion_totals(negative)
    assert totals["Sadness"] == 20
    assert totals["Anger"] == 10
    assert totals["Fear"] == 10
    assert list(totals.index) == ["Anger", "Sadness", "Fear"]


def test_category_contribution_to_emotion_volume(dataset1_reviews):
    negative = dataset1_reviews[dataset1_reviews["sentiment"] == "Negative"]
    contrib = category_contribution_to_emotion_volume(negative)
    sadness_row = contrib[contrib["emotion"] == "Sadness"].iloc[0]
    assert sadness_row["category_count"] == 20
    assert sadness_row["share_of_emotion_total_pct"] == 100.0  # only category A has Sadness


def test_within_category_emotion_share_and_support_flag(dataset1_reviews):
    negative = dataset1_reviews[dataset1_reviews["sentiment"] == "Negative"]
    shares = within_category_emotion_share(negative, min_negative_reviews=30)
    cat_a_sadness = shares[(shares["product_category"] == "A") & (shares["emotion"] == "Sadness")].iloc[0]
    assert cat_a_sadness["within_category_share_pct"] == pytest.approx(20 / 30 * 100, abs=0.01)
    assert bool(cat_a_sadness["supported"]) is True  # category A has 30 negative reviews
    cat_b_fear = shares[(shares["product_category"] == "B") & (shares["emotion"] == "Fear")].iloc[0]
    assert bool(cat_b_fear["supported"]) is False  # category B has only 10 negative reviews


def test_dominant_negative_emotion_per_category(dataset1_reviews):
    negative = dataset1_reviews[dataset1_reviews["sentiment"] == "Negative"]
    dominant = dominant_negative_emotion_per_category(negative).set_index("category")
    assert dominant.loc["A", "dominant_emotion"] == "Sadness"
    assert dominant.loc["B", "dominant_emotion"] == "Fear"
