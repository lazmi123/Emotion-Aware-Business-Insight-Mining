"""WHAT-WHERE-HOW business-insight synthesis (Sec. 3.15 / Equations 3.9-3.10, 3.21-3.23).

Three parallel, independently-denominated evidence streams:

WHAT
    Dataset 2 aspect prevalence and aspect-sentiment distribution.
WHERE
    Dataset 1 product-category negative-review volume and rate.
HOW
    Dataset 1 negative-emotion (Anger/Sadness/Fear) volume and
    within-category share.

These functions never join Dataset 1 and Dataset 2, never pool their
counts, and never claim a causal or row-level relationship between aspects,
categories, and emotions -- consistent with the interpretation boundaries
in Table 3.11.
"""

from __future__ import annotations

import pandas as pd

from emotion_aware_mining.config import BUSINESS_INSIGHT_CONFIG, NEGATIVE_EMOTIONS

# --------------------------------------------------------------------------
# WHAT: Dataset 2 aspect evidence
# --------------------------------------------------------------------------

def aspect_prevalence(aspect_observations: pd.DataFrame, aspect_col: str = "aspect") -> pd.DataFrame:
    """Aspect prevalence as a share of all aspect observations (Eq. 3.21)."""

    total = len(aspect_observations)
    counts = aspect_observations[aspect_col].value_counts()
    return pd.DataFrame(
        {
            "aspect": counts.index,
            "observations": counts.values,
            "prevalence_pct": (counts.values / total * 100).round(2),
        }
    ).reset_index(drop=True)


def aspect_sentiment_distribution(
    aspect_observations: pd.DataFrame, aspect_col: str = "aspect", sentiment_col: str = "sentiment"
) -> pd.DataFrame:
    """Positive/Negative/Neutral distribution within each aspect (Sec. 4.9.1)."""

    grouped = aspect_observations.groupby(aspect_col)[sentiment_col].value_counts(normalize=False).unstack(fill_value=0)
    pct = grouped.div(grouped.sum(axis=1), axis=0) * 100
    pct = pct.add_suffix("_pct").round(2)
    result = grouped.join(pct)
    result["denominator"] = grouped.sum(axis=1)
    return result.reset_index()


# --------------------------------------------------------------------------
# WHERE: Dataset 1 product-category evidence
# --------------------------------------------------------------------------

def category_negative_volume_and_rate(
    reviews: pd.DataFrame,
    category_col: str = "product_category",
    sentiment_col: str = "sentiment",
    negative_label: str = "Negative",
    min_reviews_for_rate: int = BUSINESS_INSIGHT_CONFIG.min_category_reviews_for_rate,
) -> pd.DataFrame:
    """Negative volume and within-category negative rate per category (Eq. 3.9-3.10, 3.22).

    Volume and rate are returned side by side but must be interpreted
    separately (Sec. 3.7.2, 4.10): a large category can have high volume and
    a low rate, or vice versa. `rate_eligible` flags categories meeting the
    minimum-support rule used for the "eligible" ranking in Table 4.13.
    """

    totals = reviews.groupby(category_col).size().rename("total_reviews")
    negatives = (
        reviews[reviews[sentiment_col] == negative_label]
        .groupby(category_col)
        .size()
        .rename("negative_reviews")
    )
    out = pd.concat([totals, negatives], axis=1).fillna(0)
    out["negative_reviews"] = out["negative_reviews"].astype(int)
    out["negative_rate_pct"] = (out["negative_reviews"] / out["total_reviews"] * 100).round(2)
    out["rate_eligible"] = out["total_reviews"] >= min_reviews_for_rate
    return out.reset_index().rename(columns={category_col: "product_category"})


# --------------------------------------------------------------------------
# HOW: Dataset 1 negative-emotion evidence
# --------------------------------------------------------------------------

def negative_emotion_totals(reviews: pd.DataFrame, emotion_col: str = "emotion") -> pd.Series:
    """Global Anger/Sadness/Fear totals among Negative reviews (Table 4.14)."""

    return reviews[emotion_col].value_counts().reindex(NEGATIVE_EMOTIONS).fillna(0).astype(int)


def category_contribution_to_emotion_volume(
    negative_reviews: pd.DataFrame, category_col: str = "product_category", emotion_col: str = "emotion"
) -> pd.DataFrame:
    """Each category's share of the *global* total for one emotion (Sec. 4.11.2)."""

    totals = negative_emotion_totals(negative_reviews, emotion_col=emotion_col)
    counts = negative_reviews.groupby([emotion_col, category_col]).size().rename("category_count")
    frame = counts.reset_index()
    frame["emotion_total"] = frame[emotion_col].map(totals)
    frame["share_of_emotion_total_pct"] = (frame["category_count"] / frame["emotion_total"] * 100).round(2)
    return frame.sort_values(["emotion", "share_of_emotion_total_pct"], ascending=[True, False]).reset_index(drop=True)


def within_category_emotion_share(
    negative_reviews: pd.DataFrame,
    category_col: str = "product_category",
    emotion_col: str = "emotion",
    min_negative_reviews: int = BUSINESS_INSIGHT_CONFIG.min_negative_reviews_for_emotion_share,
) -> pd.DataFrame:
    """Emotion share *within* each category's own Negative reviews (Eq. 3.23).

    Only categories with at least `min_negative_reviews` Negative reviews
    are flagged as `supported`, matching the 30-review threshold used for
    Table 4.16.
    """

    category_totals = negative_reviews.groupby(category_col).size().rename("category_negative_reviews")
    counts = negative_reviews.groupby([category_col, emotion_col]).size().rename("count")
    frame = counts.reset_index().merge(category_totals, on=category_col)
    frame["within_category_share_pct"] = (frame["count"] / frame["category_negative_reviews"] * 100).round(2)
    frame["supported"] = frame["category_negative_reviews"] >= min_negative_reviews
    return frame


def dominant_negative_emotion_per_category(
    negative_reviews: pd.DataFrame, category_col: str = "product_category", emotion_col: str = "emotion"
) -> pd.DataFrame:
    """Unique dominant emotion per category, flagging ties and empty categories (Table 4.17).

    A category is "tied" when two or more emotions share the maximum count,
    and "not_applicable" when it has zero Negative reviews.
    """

    counts = negative_reviews.groupby([category_col, emotion_col]).size().unstack(fill_value=0)
    results = []
    for category, row in counts.iterrows():
        total = row.sum()
        if total == 0:
            results.append({"category": category, "status": "not_applicable", "dominant_emotion": None})
            continue
        max_count = row.max()
        winners = row[row == max_count].index.tolist()
        if len(winners) > 1:
            results.append({"category": category, "status": "tied", "dominant_emotion": winners})
        else:
            results.append({"category": category, "status": winners[0], "dominant_emotion": winners[0]})
    return pd.DataFrame(results)
