from emotion_aware_mining.data.preprocessing import (
    build_dual_representations,
    to_text_ml,
    to_text_transformer,
)
from emotion_aware_mining.data.schema_audit import classify_script


def test_to_text_ml_lowercases_and_strips_symbols():
    assert to_text_ml("Great Product!! 😍 https://x.co @seller") == "great product"


def test_to_text_transformer_preserves_case_and_emoji():
    text = to_text_transformer("Great product!! 😍")
    assert "Great" in text
    assert "😍" in text
    assert "!!" in text


def test_build_dual_representations_keys():
    out = build_dual_representations("Bhalo na, kharap product.")
    assert set(out.keys()) == {"text_ml", "text_transformer"}
    assert out["text_ml"] == "bhalo na kharap product"


def test_classify_script_bangla_only():
    assert classify_script("এই পণ্যটি খুব ভালো") == "Bangla"


def test_classify_script_english_only():
    assert classify_script("This product is great") == "English/Banglish"


def test_classify_script_mixed():
    assert classify_script("Product ভালো hoyeche") == "Mixed"


def test_classify_script_other_for_symbols_only():
    assert classify_script("!!! 😀 123") == "Other"
