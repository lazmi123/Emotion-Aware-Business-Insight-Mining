# Emotion-Aware Business Insight Mining

**Emotion-Aware Sentiment Classification and Aspect-Informed Business Insight Mining from Bangladeshi E-Commerce Reviews: A Comparison of BanglishBERT and Traditional Machine Learning**

[![Tests](https://img.shields.io/badge/tests-30%20passing-brightgreen)](tests)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-informational)](LICENSE)
[![Thesis](https://img.shields.io/badge/thesis-135%20pages-orange)](paper)

A Bachelor's thesis (BUP, 2026) packaged as a reproducible mini research
project: full paper, methodology, reference code, generated results, and an
interactive business-insight dashboard — so a reviewer can evaluate the
research quality directly, not just read a one-line résumé bullet.

> Abdullah Al Ifaque · Lazmi Mehedi Chowdhury · Tasnima Tabassum Bipasha · Ariyana Rubaiya Chowdhury
> Department of Computer Science and Engineering, Bangladesh University of Professionals
> Supervisor: Prof. Tahsina Farah Sanam (Institute of Appropriate Technology, BUET) — July 2026

---

## TL;DR

Bangladeshi e-commerce reviews mix Bangla, English, Banglish, and emojis,
and a simple Positive/Negative label can't say *what* was discussed,
*where* dissatisfaction concentrates, or *how* it's expressed. This project:

1. Compares **TF-IDF + traditional ML** (Naive Bayes, Logistic Regression,
   Linear SVM) against **standard and class-weighted BanglishBERT** for
   binary sentiment and five-class emotion classification, under a
   leakage-safe, validation-selected, one-time-protected-test protocol.
2. Organizes independent aspect, category, and negative-emotion evidence
   through a bounded **WHAT–WHERE–HOW** business-insight framework —
   without ever merging the two source datasets.

| Task | Traditional ML (selected) | BanglishBERT (weighted, selected) | Gain |
|---|---|---|---|
| Sentiment (binary) | Macro-F1 **0.8220** (Linear SVM) | Macro-F1 **0.8871** | **+0.0650** |
| Emotion (5-class) | Macro-F1 **0.4593** (Logistic Regression) | Macro-F1 **0.5352** | **+0.0759** |

![Model comparison](results/figures/02_model_comparison_macro_f1.png)

---

## Table of contents

- [Thesis abstract](docs/01_abstract.md)
- [Problem statement](docs/02_problem_statement.md)
- [Dataset](docs/03_dataset.md)
- [Methodology](docs/04_methodology.md)
- [Models used](docs/05_models.md)
- [Results](docs/06_results.md)
- [System architecture](docs/07_system_architecture.md)
- [Limitations & future work](docs/08_limitations_and_future_work.md)
- [Research paper (PDF)](paper)
- [Presentation slides](slides)
- [Interactive dashboard](dashboard)
- [Reference code](src/emotion_aware_mining)
- [Notebook walkthrough](notebooks)

## Repository structure

```
.
├── docs/                  # narrative write-up: abstract → architecture (start here)
├── paper/                 # full 135-page thesis PDF + citation info
├── slides/                # Marp slide deck summarizing the thesis
├── src/emotion_aware_mining/  # reference implementation of the full pipeline
├── tests/                 # 30 pytest tests covering the pipeline's core logic
├── results/               # canonical result tables (CSV) + generated figures (PNG)
├── dashboard/              # interactive Plotly business-insight dashboard + screenshots
├── notebooks/              # runnable walkthrough notebook (no raw data required)
├── data/                   # dataset citations + download instructions (no raw data committed)
├── requirements.txt / requirements-training.txt
├── pyproject.toml          # `pip install -e .` for the emotion_aware_mining package
└── CITATION.cff
```

## Thesis abstract

This study develops an emotion-aware sentiment classification and
aspect-informed business insight framework for Bangladeshi e-commerce
reviews. Two independent datasets were used: Dataset 1 for binary
sentiment and five-class emotion classification, and Dataset 2 for
descriptive aspect–sentiment analysis. TF-IDF-based Naive Bayes, Logistic
Regression, and Linear SVM models were compared with standard and
class-weighted BanglishBERT. On the protected test sets, **weighted
BanglishBERT achieved Macro-F1 scores of 0.8871 for sentiment and 0.5352
for emotion**, outperforming the selected traditional baselines of 0.8220
and 0.4593. Business evidence was organized through a controlled
WHAT–WHERE–HOW framework covering aspects, product categories, and
negative-emotion patterns. The findings demonstrate the value of
contextual modelling while highlighting class imbalance, emotion
ambiguity, cross-dataset separation, and the need for human-reviewed
decision support.

Full abstract with context: [`docs/01_abstract.md`](docs/01_abstract.md).

## Problem statement

Online reviews are a rich source of customer evidence, but volume,
linguistic variation (Bangla/English/Banglish/mixed script/emoji), and
unstructured form make them hard to analyze consistently. Sentiment alone
can't identify *what* is discussed or *how* dissatisfaction is expressed;
strong class imbalance (85.6% Positive, 59% Happy) can hide poor
minority-class recognition behind high accuracy; and the two available
evidence sources (review-level sentiment/emotion vs. annotated aspects)
have no shared identifier, so they must be interpreted in parallel rather
than merged. Full statement, including explicit scope boundaries:
[`docs/02_problem_statement.md`](docs/02_problem_statement.md).

## Dataset

| | Dataset 1 (Rashid et al., 2024) | Dataset 2 (Shakil & Talukder, 2025) |
|---|---|---|
| Source | Daraz + Pickaboo reviews | Annotated Daraz electronics reviews |
| Size | 75,074 reviews (152 categories) | 3,587 reviews → 5,399 aspect observations |
| Labels | Sentiment (2), Emotion (5) | Aspect (5) × Sentiment (3) |
| Role | Classification + category/emotion evidence | Descriptive aspect-sentiment evidence (WHAT) |

No raw review data is committed to this repository — see
[`data/README.md`](data/README.md) for dataset DOIs and download
instructions, and [`docs/03_dataset.md`](docs/03_dataset.md) for full
label distributions, script-type breakdowns, and the exact modeling
partitions used.

## Methodology

Structural audit → dual `text_ml`/`text_transformer` preprocessing →
task-specific conflict removal → leakage-verified stratified 80/10/10
split → TF-IDF baselines *and* standard/class-weighted BanglishBERT →
validation-based selection → one-time protected-test evaluation → error,
confidence, and subgroup analysis → parallel WHAT-WHERE-HOW synthesis.

```mermaid
flowchart LR
    A["Raw reviews"] --> B["Audit + dual\npreprocessing"]
    B --> C["Leakage-safe\n80/10/10 split"]
    C --> D["Traditional ML\n(TF-IDF)"]
    C --> E["BanglishBERT\n(standard / weighted)"]
    D --> F["Validation-based\nselection"]
    E --> F
    F --> G["One-time\nprotected test"]
    G --> H["WHAT-WHERE-HOW\nbusiness synthesis"]
```

Every step is implemented and tested in
[`src/emotion_aware_mining/`](src/emotion_aware_mining). Full detail,
hyperparameters, and equations: [`docs/04_methodology.md`](docs/04_methodology.md)
and the fuller diagrams in [`docs/07_system_architecture.md`](docs/07_system_architecture.md).

## Models used

- **Traditional ML:** Multinomial Naive Bayes, Logistic Regression, Linear
  SVM over TF-IDF features (unigrams+bigrams, 50k features).
- **Transformer:** [`csebuetnlp/banglishbert`](https://huggingface.co/csebuetnlp/banglishbert),
  fine-tuned with both standard and class-weighted cross-entropy loss for
  each task.
- Selection is always based on **validation Macro-F1**, never accuracy or
  test performance. Full configuration tables:
  [`docs/05_models.md`](docs/05_models.md).

## Results

![Emotion class-wise F1](results/figures/04_emotion_classwise_f1.png)

- **Sentiment (RQ1):** BanglishBERT Macro-F1 **0.8871** vs. Linear SVM
  **0.8220** (+0.0650); Negative-class F1 improved from 0.7138 → 0.8160.
- **Emotion (RQ2):** BanglishBERT Macro-F1 **0.5352** vs. Logistic
  Regression **0.4593** (+0.0759); Happy strongest (F1=0.73), Fear weakest
  (F1=0.22, n=110).
- **Class weighting (RQ3):** improves minority-class recall/F1 in both
  tasks (e.g. Fear F1 0.032→0.251) at the cost of some accuracy/precision —
  a genuine trade-off, not a free win.
- **Business evidence (RQ4):** Product quality = broadest WHAT concern;
  Packaging = highest WHAT negative rate; Motorcycle Parts & Spares =
  highest eligible WHERE negative rate; Sadness dominant in 55% of
  categories for HOW.

Full numbers, all 9 figures, and the per-RQ summary table:
[`docs/06_results.md`](docs/06_results.md). Raw CSVs:
[`results/tables/`](results/tables).

## System architecture

See [`docs/07_system_architecture.md`](docs/07_system_architecture.md) for
the full pipeline diagram, repository-layout diagram, model-selection
protocol diagram, and the interpretation-boundary matrix that keeps the
WHAT-WHERE-HOW synthesis from over-claiming (e.g. it can never produce a
row-level "this Anger review was about Packaging" claim, because Dataset 1
and Dataset 2 share no identifier).

## Dashboard screenshots

An interactive dashboard ([`dashboard/`](dashboard)) visualizes model
performance and the WHAT-WHERE-HOW evidence from the same published
aggregate tables used throughout this repo:

![Dashboard overview](dashboard/screenshots/01_overview_and_model_performance.png)

![Dashboard business evidence](dashboard/screenshots/02_what_where_how_business_evidence.png)

Build it yourself: `python dashboard/build_dashboard.py`, then open
`dashboard/output/index.html`.

## Research paper (PDF)

The complete 135-page thesis is in [`paper/`](paper), with a
section-by-section map to this repository in
[`paper/README.md`](paper/README.md).

## Code

The full pipeline — data audit, dual preprocessing, leakage-safe
splitting, TF-IDF baselines, BanglishBERT fine-tuning (standard +
class-weighted), evaluation metrics, and WHAT-WHERE-HOW synthesis — is
implemented as an installable Python package in
[`src/emotion_aware_mining/`](src/emotion_aware_mining), with **30 passing
pytest tests** covering the core logic:

```bash
pip install -e ".[dev]"
pytest                      # 30 passed
python results/build_tables.py       # regenerate results/tables/*.csv
python results/generate_figures.py   # regenerate results/figures/*.png
python dashboard/build_dashboard.py  # regenerate the interactive dashboard
```

No raw review data is required for any of the above — only for the
optional end-to-end training pipeline (`pip install -e ".[training]"`),
which needs the third-party datasets described in
[`data/README.md`](data/README.md).

## Presentation slides

A [Marp](https://marp.app/) slide deck summarizing the thesis is in
[`slides/presentation.md`](slides/presentation.md) — render it with
`marp slides/presentation.md --pdf` or view it directly as Markdown.

## Reproducing everything from scratch

```bash
git clone <this-repo>
cd emotion-aware-mining
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,dashboard]"
pytest                                  # verify the pipeline logic
python results/build_tables.py          # rebuild results/tables/*.csv
python results/generate_figures.py      # rebuild results/figures/*.png
python dashboard/build_dashboard.py     # rebuild dashboard/output/index.html
jupyter nbconvert --to notebook --execute --inplace \
  notebooks/01_business_insight_walkthrough.ipynb
```

## Citation

See [`CITATION.cff`](CITATION.cff) or:

```bibtex
@thesis{alifaque2026emotionaware,
  title        = {Emotion-Aware Sentiment Classification and Aspect-Informed
                   Business Insight Mining from Bangladeshi E-Commerce Reviews:
                   A Comparison of BanglishBERT and Traditional Machine Learning},
  author       = {Al Ifaque, Abdullah and Chowdhury, Lazmi Mehedi and
                   Bipasha, Tasnima Tabassum and Chowdhury, Ariyana Rubaiya},
  year         = {2026},
  school       = {Bangladesh University of Professionals},
  type         = {Bachelor's Thesis}
}
```

## License

Code, documentation, and generated results are MIT-licensed (see
[`LICENSE`](LICENSE)). The thesis PDF is the authors' own academic work.
The two underlying review datasets are third-party works under their own
licenses and are **not** redistributed here — see
[`data/README.md`](data/README.md).
