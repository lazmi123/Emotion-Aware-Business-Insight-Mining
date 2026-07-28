# Limitations and Future Work

Full detail: Sections 5.8, 6.6, and 6.7 of the [thesis PDF](../paper).

## Limitations

1. **Observational, imbalanced datasets.** Positive, Happy, and Love
   labels dominate Dataset 1; Fear has only 1,153 examples (1.54%) and 110
   in the protected test set. Reviews are often short, informal, or
   ambiguous, and the two data sources are unevenly represented across
   product categories.
2. **Single transformer, single split structure.** Only BanglishBERT was
   evaluated; no external-domain or temporal validation, no repeated data
   splits, and no formal probability calibration were performed. Emotion
   performance remained uneven, and some errors were produced with high
   confidence.
3. **Descriptive-only aspect analysis.** Dataset 2 aspects were analyzed
   from existing annotations — no aspect-extraction model, aspect-sentiment
   classifier, or joint sentiment–emotion–aspect model was trained. Dataset
   1 and Dataset 2 have no shared row key, common denominator, or validated
   category–aspect mapping.
4. **No operational validation.** The study did not implement live
   monitoring, execute the proposed pilots, test business interventions,
   measure financial impact, or establish production readiness. The
   business findings remain descriptive and evidence-controlled.

### Validity threats and applied controls

| Validity area | Main threat | Control applied | Remaining limitation |
|---|---|---|---|
| Construct | Labels may simplify complex customer experiences | Clear definitions and interpretation boundaries | Labels cannot capture every meaning |
| Internal | Duplicate leakage, label conflict, or test-based selection | Conflict handling, fixed splits, leakage checks, protected testing | Annotation and observational effects remain |
| External | Dataset- and period-specific findings | Explicitly bounded conclusions | No external or temporal validation |
| Conclusion | Imbalance, small classes, one test split | Macro-F1, balanced accuracy, class-wise metrics, support reporting | No significance testing or repeated splits |
| Data & annotation | Ambiguity and annotator subjectivity | Mixed-pair and low-support warnings | Original annotations not independently revalidated |

## Future research

- **Model breadth:** compare BanglishBERT with additional pretrained
  models (e.g. BanglaBERT, mBERT, XLM-R) under the same fixed-partition,
  protected-test protocol.
- **Generalizability:** evaluate on external datasets from other
  platforms, product domains, and time periods.
- **Emotion modeling:** improve annotation quality and support for Fear
  and other minority classes; explore hierarchical or multi-label emotion
  modeling for reviews expressing overlapping emotions; study whether
  confidence scores can be calibrated into reliable probabilities.
- **Aspect extraction:** train and evaluate a dedicated aspect-extraction /
  aspect-sentiment model on approved labelled data, rather than relying on
  existing annotations descriptively.
- **Linked data:** build a deliberately linked dataset containing
  consistent review, category, aspect, sentiment, and emotion information
  to support a genuine category–aspect–emotion analysis — the current
  WHAT–WHERE–HOW framework is explicitly a *parallel*, not *linked*,
  synthesis because no such dataset currently exists.
- **Temporal analysis:** study changes in review patterns and model drift
  across comparable periods, and follow up with human-reviewed offline
  pilots for complaint monitoring, category sentiment tracking, aspect
  monitoring, and emotion analysis — always with ethical review and
  separate operational approval before any move toward deployment.

## What this means for anyone building on this repository

The reference implementation in `src/emotion_aware_mining/` is written to
make these boundaries hard to violate accidentally:

- `evaluation/business_insight.py` never accepts both Dataset 1 and
  Dataset 2 in the same function — there is no code path that could produce
  a row-level category–aspect–emotion claim.
- `evaluation/metrics.py` always returns class-wise results alongside
  aggregate metrics, so minority-class performance cannot be silently
  dropped from a report.
- `evaluation/business_insight.py` tags every category/aspect finding with
  an explicit `rate_eligible` / `supported` boolean rather than silently
  filtering low-support rows, so downstream users are forced to make an
  explicit choice about how to treat them.

If you extend this project, the most valuable next step (per the thesis's
own future-work section) is comparing additional pretrained transformers
under the exact same fixed-partition, validation-selected, protected-test
protocol already implemented here.
