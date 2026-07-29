# `emotion_aware_mining` — reference implementation

A reproducible implementation of the methodology described in
[`docs/04_methodology.md`](../docs/04_methodology.md). Install in editable
mode from the repository root:

```bash
pip install -e .                       # core (pandas, numpy, scikit-learn)
pip install -e ".[training]"           # + torch/transformers for BanglishBERT
pip install -e ".[dashboard]"          # + plotly/matplotlib
pip install -e ".[dev]"                # + pytest/ruff
```

## Package layout

```
emotion_aware_mining/
├── config.py                  # every hyperparameter, one place (Tables 3.8-3.10)
├── data/
│   ├── schema_audit.py        # missing/duplicate/script-type audit (Sec. 3.4)
│   ├── preprocessing.py       # dual text_ml / text_transformer representations (Sec. 3.5)
│   └── splitting.py           # conflict removal + leakage-safe 80/10/10 split (Sec. 3.6)
├── features/
│   └── tfidf.py                # TF-IDF vectorizer, train-only fitting (Sec. 3.9.2)
├── models/
│   ├── traditional_baselines.py  # NB / LogReg / LinearSVC search + selection (Sec. 3.9)
│   └── banglishbert.py           # standard & class-weighted fine-tuning (Sec. 3.10-3.11)
├── evaluation/
│   ├── metrics.py              # Macro-F1, class-wise, confusion, error analysis (Sec. 3.13-3.14)
│   └── business_insight.py     # WHAT-WHERE-HOW synthesis (Sec. 3.15)
└── pipeline/                   # thin CLI entry points wiring the above together
    ├── train_baselines.py
    ├── train_banglishbert.py
    └── business_insight_report.py
```

## Design notes

- **Lazy heavy imports.** `models/banglishbert.py` only imports
  `torch`/`transformers` inside function bodies, so the rest of the package
  (evaluation, business-insight synthesis, CLIs that don't need a GPU)
  works with just `requirements.txt` installed.
- **One config, two experiments.** `train_banglishbert(..., class_weights=None)`
  vs. `train_banglishbert(..., class_weights=compute_class_weights(...))`
  is the *only* difference between the standard and class-weighted runs —
  everything else (checkpoint, tokenizer, hyperparameters, seed) is shared,
  which is what makes the RQ3 comparison in the thesis valid.
- **No cross-dataset joins.** Every function in `business_insight.py` takes
  either a Dataset-1-shaped or a Dataset-2-shaped DataFrame, never both —
  see [`docs/07_system_architecture.md`](../docs/07_system_architecture.md)
  for why that boundary is enforced structurally.

## Tests

```bash
pytest                 # 30 tests covering preprocessing, splitting,
                        # metrics, business-insight math, and baseline search
```

## Quick example

```python
from emotion_aware_mining.data.preprocessing import build_dual_representations
from emotion_aware_mining.data.schema_audit import classify_script
from emotion_aware_mining.evaluation.business_insight import category_negative_volume_and_rate

build_dual_representations("Product ভালো but দেরিতে delivery হইছে!! 😡")
# {'text_ml': 'product ভালো but দেরিতে delivery হইছে',
#  'text_transformer': 'Product ভালো but দেরিতে delivery হইছে!! 😡'}

classify_script("Product ভালো but দেরিতে delivery হইছে")
# 'Mixed'
```
