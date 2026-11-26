# FinSent-LoRA

Is a fine-tuned transformer actually worth it over a TF-IDF baseline for financial
sentiment? This repo answers that with fixed splits, a decision rule written before
any training, and a production trade-off comparison.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,baseline]"
pytest                                         # split-integrity tests (no downloads)
python -m finsent.data --config configs/data.yaml   # downloads data, writes data/splits/
```

## Data

| Dataset | Source | Notes |
|---|---|---|
| PhraseBank 50% agree | `takala/financial_phrasebank` | Superset, split once 70/15/15 |
| PhraseBank all agree | same | Subset; inherits the 50agree split assignments |
| FiQA headlines | `TheFinAI/fiqa-sentiment-classification` | Continuous score → 3 classes, \|score\| ≤ 0.1 = neutral; re-split 70/15/15 |

Sentences are deduplicated before splitting; duplicates with conflicting labels are dropped.

## Evaluation protocol (fixed before training)

- **Primary metric:** macro-F1 (neutral is the majority class, so accuracy flatters).
- **Also reported:** per-class F1, confusion matrix, error-type breakdown.
- **Model selection** uses validation only. Test is scored once per final model.
- **Seeds:** 3 per configuration, reported as mean ± std.

## Decision rule (written before seeing any results)

A neural model replaces the baseline only if, on **validation**:

1. Mean macro-F1 beats the TF-IDF + LR baseline by **≥ 3 points**, and the gap is
   larger than 2× the seed std; **and**
2. It improves on at least **two** of the baseline's error types
   (negation, comparisons, context-dependent wording, number-heavy).

If it fails on `allagree` but passes on `50agree` / FiQA, the harder subsets become
the headline result.

## Results

_TBD. Filled in after Phase 2 and Phase 4._
