# Fine-Tuning an English-to-Persian Transformer with Persian Normalization

Fine-tuning a pretrained multilingual Transformer for English-to-Persian translation, testing
whether normalizing inconsistent Persian character encodings before training improves
translation quality. Built as part of an Advanced Data Mining course project (Spring 2026).

## Summary

- **Data**: ParsiNLU English-Persian translation (integrates Mizan, TEP, and Global Voices;
  ~1.62M pairs) — a fixed-seed 20,000-sentence training subset, evaluated on 1,000 ParsiNLU test
  examples, plus 500 examples from OPUS-100 English-Persian as an independent external
  evaluation set.
- **Model**: a pretrained multilingual sequence-to-sequence Transformer, fine-tuned twice —
  once on raw Persian targets, once on normalized Persian targets — with everything else (data,
  seed, epochs) held identical.
- **Original contribution**: (1) a transparent Persian text normalizer (unifies Arabic/Persian
  letter variants, digits, and ZWNJ usage), and (2) a full raw/normalized ablation — each model
  evaluated under both raw and normalized BLEU/chrF scoring — to separate genuine
  translation-quality gains from superficial character-encoding mismatches.

**ParsiNLU evaluation**

| Training | Scoring | BLEU | chrF |
|---|---|---|---|
| Raw targets | Raw | 3.83 | 21.18 |
| Raw targets | Normalized | **3.97** | **21.72** |
| Normalized targets | Raw | 3.78 | 21.07 |
| Normalized targets | Normalized | 3.90 | 21.61 |

**OPUS-100 external evaluation**

| Training | Scoring | BLEU | chrF |
|---|---|---|---|
| Raw targets | Raw | 5.71 | 25.96 |
| Raw targets | Normalized | 7.66 | 30.48 |
| Normalized targets | Raw | 5.75 | 26.25 |
| Normalized targets | Normalized | **8.05** | **31.23** |

Training-target normalization alone gave no measurable gain on ParsiNLU, but normalizing both
hypothesis and reference before scoring consistently improved both models on both evaluation
sets — Persian orthographic inconsistency measurably affects automatic evaluation on its own.
The effect of normalized *training* was small on ParsiNLU but clearer on OPUS-100, where the
normalized-trained model reached the best result of the whole experiment. Full writeup,
including the cross-attention analysis and qualitative translation examples, is in
[`report.md`](./report.md).

## Running it

Self-contained, runs top to bottom in Google Colab with a GPU runtime. Downloads ParsiNLU,
OPUS-100, and the pretrained model automatically — no manual data setup needed.

1. Open `notebook.ipynb` in Colab.
2. Set **Runtime > Change runtime type > GPU**.
3. **Runtime > Run all**.

## Dependencies

Installed automatically by the first cell: `transformers`, `datasets`, `evaluate`, `sacrebleu`,
`sentencepiece`, `accelerate`, `torch`. No local setup needed if running in Colab.

## Reproducibility

Random seed fixed at 42 throughout. Both fine-tuning runs use identical data, data order,
hyperparameters, and pretrained starting weights — Persian-target normalization is the only
variable that differs between them.