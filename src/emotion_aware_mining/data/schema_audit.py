"""Structural audit utilities (Sec. 3.4 of the thesis).

These functions implement the schema, duplicate, and script-type checks
that were applied to Dataset 1 and Dataset 2 before any modeling. They are
dataset-agnostic: pass in any DataFrame with a text column and (optionally)
label columns.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

_BANGLA_RE = re.compile(r"[\u0980-\u09FF]")
_LATIN_RE = re.compile(r"[A-Za-z]")


@dataclass(frozen=True)
class AuditSummary:
    raw_records: int
    missing_text: int
    exact_duplicates: int
    final_records: int
    empty_after_cleaning: int


def audit_missing_and_duplicates(df: pd.DataFrame, text_col: str, cleaned_text_col: str | None = None) -> AuditSummary:
    """Reproduces Table 3.3's structural-audit and cleaning summary."""

    raw_records = len(df)
    missing_text = int(df[text_col].isna().sum() | (df[text_col].astype(str).str.strip() == "").sum())
    deduped = df.drop_duplicates(subset=[text_col])
    exact_duplicates = raw_records - len(deduped)

    empty_after_cleaning = 0
    if cleaned_text_col is not None and cleaned_text_col in deduped.columns:
        empty_after_cleaning = int((deduped[cleaned_text_col].astype(str).str.strip() == "").sum())

    return AuditSummary(
        raw_records=raw_records,
        missing_text=missing_text,
        exact_duplicates=exact_duplicates,
        final_records=len(deduped),
        empty_after_cleaning=empty_after_cleaning,
    )


def classify_script(text: str) -> str:
    """Assigns Bangla / English-Banglish / Mixed / Other per Equation 3.7.

    Script type is a coarse, rule-based signal for descriptive and subgroup
    analysis only -- it is never used as a predictive feature.
    """

    if not isinstance(text, str) or not text:
        return "Other"
    has_bangla = bool(_BANGLA_RE.search(text))
    has_latin = bool(_LATIN_RE.search(text))
    if has_bangla and has_latin:
        return "Mixed"
    if has_bangla:
        return "Bangla"
    if has_latin:
        return "English/Banglish"
    return "Other"


def script_type_distribution(df: pd.DataFrame, text_col: str) -> pd.Series:
    """Table 3.4: script-type distribution (counts)."""

    return df[text_col].map(classify_script).value_counts()


def find_repeated_text_label_conflicts(df: pd.DataFrame, text_col: str, label_col: str) -> pd.DataFrame:
    """Identifies repeated-text groups whose label is inconsistent (Sec. 3.4.2, Eq. 3.8).

    Returns one row per conflicting group with the distinct labels observed
    and the number of affected rows, matching the sentiment/emotion conflict
    counts reported in Sections 3.4.2 and 3.6.1.
    """

    groups = df.groupby(text_col)[label_col].agg(lambda s: sorted(s.unique()))
    conflicts = groups[groups.map(len) > 1]
    sizes = df.groupby(text_col).size()
    return pd.DataFrame(
        {
            "distinct_labels": conflicts,
            "group_size": sizes.loc[conflicts.index],
        }
    ).reset_index()
