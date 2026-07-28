"""Dual text-representation strategy (Sec. 3.5 / Table 3.5).

Two representations are derived from every review:

``text_ml``
    Strong lexical normalization for TF-IDF-based traditional classifiers.
``text_transformer``
    Light, context-preserving normalization for BanglishBERT.

Excessive cleaning is deliberately avoided for ``text_transformer`` because
punctuation, emojis, and mixed scripts can carry sentiment/emotion signal
that a contextual model can use, but a bag-of-words model cannot.
"""

from __future__ import annotations

import re
import unicodedata

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_HANDLE_RE = re.compile(r"[@#]\w+")
_MULTI_WS_RE = re.compile(r"\s+")
# Keep Bangla, Latin letters/digits, and whitespace; drop most punctuation/symbols.
_ML_KEEP_RE = re.compile(r"[^\u0980-\u09FFA-Za-z0-9\s]")


def normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def to_text_transformer(raw_text: str) -> str:
    """Light preprocessing that preserves context for BanglishBERT.

    Only removes control characters and collapses whitespace; punctuation,
    emojis, casing, and code-mixing are left untouched.
    """

    if not isinstance(raw_text, str):
        return ""
    text = normalize_unicode(raw_text)
    text = "".join(ch for ch in text if ch.isprintable() or ch.isspace())
    text = _MULTI_WS_RE.sub(" ", text).strip()
    return text


def to_text_ml(raw_text: str) -> str:
    """Stronger lexical normalization for TF-IDF-based traditional models."""

    if not isinstance(raw_text, str):
        return ""
    text = normalize_unicode(raw_text)
    text = _URL_RE.sub(" ", text)
    text = _HANDLE_RE.sub(" ", text)
    text = _ML_KEEP_RE.sub(" ", text)
    text = text.lower()
    text = _MULTI_WS_RE.sub(" ", text).strip()
    return text


def build_dual_representations(raw_text: str) -> dict[str, str]:
    """Convenience wrapper returning both representations for one review."""

    return {
        "text_ml": to_text_ml(raw_text),
        "text_transformer": to_text_transformer(raw_text),
    }
