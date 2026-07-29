# System Architecture

This document shows how data, models, and evidence flow through the
project, and reproduces the interpretation-boundary rules that keep the
WHAT–WHERE–HOW synthesis from over-claiming.

## End-to-end pipeline

```mermaid
flowchart TD
    subgraph Sources["Raw source datasets (external, not committed)"]
        D1[("Dataset 1\nDaraz + Pickaboo reviews\n78,130 rows")]
        D2[("Dataset 2\nAnnotated aspect reviews\n3,587 rows")]
    end

    D1 --> AUDIT1["Schema & duplicate audit\n(schema_audit.py)"]
    D2 --> AUDIT2["Schema & duplicate audit\n(schema_audit.py)"]

    AUDIT1 --> PREP["Dual text preprocessing\ntext_ml + text_transformer\n(preprocessing.py)"]
    AUDIT2 --> LONGFMT["Long-format aspect\nobservations (5,399 rows)"]

    PREP --> CONFLICT["Task-specific conflict &\nduplicate removal\n(splitting.py)"]
    CONFLICT --> SPLIT["Stratified 80/10/10 split\nseed=42, frozen"]

    SPLIT --> TFIDF["TF-IDF vectorizer\n(train-fit only)"]
    SPLIT --> TOK["BanglishBERT tokenizer"]

    TFIDF --> ML["Traditional ML search\nNB / LogReg / Linear SVM\n(traditional_baselines.py)"]
    TOK --> BERT_STD["BanglishBERT\nstandard loss"]
    TOK --> BERT_W["BanglishBERT\nclass-weighted loss"]

    ML --> SELECT["Validation-based\nmodel selection\n(Macro-F1)"]
    BERT_STD --> SELECT
    BERT_W --> SELECT

    SELECT --> FREEZE["Freeze configuration"]
    FREEZE --> TEST["One-time protected-test\nevaluation (metrics.py)"]
    TEST --> RESULTS[("results/tables/*.csv\nresults/figures/*.png")]

    LONGFMT --> WHAT["WHAT: aspect prevalence\n& sentiment (Dataset 2)"]
    SPLIT --> WHERE["WHERE: category negative\nvolume & rate (Dataset 1)"]
    SPLIT --> HOW["HOW: Anger/Sadness/Fear\nshare (Dataset 1)"]

    WHAT --> SYNTH["WHAT-WHERE-HOW synthesis\n(business_insight.py)\nparallel, never merged"]
    WHERE --> SYNTH
    HOW --> SYNTH
    SYNTH --> RESULTS

    RESULTS --> DASH["Interactive dashboard\n(build_dashboard.py)"]
    RESULTS --> DOCS["docs/ narrative + paper/"]
```

## Repository layout

```mermaid
flowchart LR
    subgraph repo["emotion-aware-mining/"]
        README["README.md — hub"]
        docs["docs/ — abstract, problem, dataset,\nmethodology, models, results,\narchitecture, limitations"]
        paper["paper/ — full thesis PDF"]
        slides["slides/ — defense slide deck"]
        src["src/emotion_aware_mining/ —\ndata, features, models,\nevaluation, pipeline"]
        tests["tests/ — pytest suite"]
        results["results/ — tables/ + figures/\n+ generator scripts"]
        dashboard["dashboard/ — interactive HTML\n+ screenshots"]
        notebooks["notebooks/ — runnable walkthrough"]
        data["data/ — README + download\ninstructions (no raw data)"]
    end
```

## Model-selection & protected-test protocol

```mermaid
flowchart LR
    A["Training data"] --> B["Fit candidate models\n(all search-space configs)"]
    B --> C["Validation-based comparison\n(Macro-F1 + class-wise)"]
    C --> D["Select, verify,\nand freeze one config"]
    D --> E["One-time protected-test\nevaluation"]
    E --> F["Save predictions, metrics,\nconfusion matrices, hashes"]
    F -.->|"No tuning or reselection\nafter this point"| D
```

## Interpretation-boundary matrix (Table 3.11)

The business-insight layer is only as trustworthy as its stated
boundaries. Every WHAT/WHERE/HOW finding in
[`06_results.md`](06_results.md) is bound by this table:

| Layer | Evidence | Allowed interpretation | Boundary |
|---|---|---|---|
| **WHAT** | Dataset 2 aspects and sentiments | Describes annotated issues and sentiment patterns | Does **not** identify aspects in Dataset 1 |
| **WHERE** | Dataset 1 categories | Describes Negative-review volume and rate | Does **not** link categories to Dataset 2 aspects |
| **HOW** | Dataset 1 negative emotions | Describes Anger/Sadness/Fear patterns | Does **not** provide psychological or causal explanations |
| **Parallel synthesis** | Separate dataset summaries | Supports bounded business interpretation | Does **not** support linkage, pooling, or causation |

## Why two datasets are never merged

Dataset 1 (review-level sentiment/emotion/category) and Dataset 2
(annotated aspect-sentiment) have **no shared review identifier**. Joining
them would silently manufacture row-level relationships (e.g. "this Anger
review was about Packaging") that the data does not support. The
architecture keeps the two evidence streams structurally separate all the
way through `business_insight.py` — there is no function anywhere in the
codebase that accepts both datasets as input and returns a joined
DataFrame.

## Design principles carried into the code

1. **Leakage-safety first** — TF-IDF fitting and class-weight computation
   only ever see the training partition (`features/tfidf.py`,
   `models/banglishbert.py`); an explicit `assert_no_text_overlap` check
   guards the split.
2. **Macro-F1 over accuracy** — every selection function
   (`traditional_baselines.py`, the BanglishBERT `compute_metrics`
   callback) optimizes for Macro-F1, not accuracy, because both tasks are
   imbalanced.
3. **Support-aware business evidence** — `business_insight.py` never drops
   low-support findings; it flags them (`rate_eligible`, `supported`
   columns) so downstream consumers can decide how much weight to give
   them.
4. **No cross-dataset joins** — enforced structurally, not just by
   convention, by keeping Dataset 1 and Dataset 2 evidence functions
   independent with no shared join key parameter.
