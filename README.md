# Fine-Tuning an English-to-Persian Transformer with Persian Normalization

Fine-tuning a pretrained multilingual Transformer for English-to-Persian translation, with an experimental study of Persian text normalization.

## Overview

This project investigates English-to-Persian neural machine translation using a pretrained sequence-to-sequence Transformer.

The main research question is:

> Does normalizing Persian script inconsistencies improve English-to-Persian translation quality?

Two otherwise identical models are fine-tuned:

1. **Raw model** — trained on the original Persian targets.
2. **Normalized model** — trained on Persian targets after applying a custom normalization pipeline.

The models are evaluated using **BLEU** and **chrF**, both on the ParsiNLU test set and on an external OPUS-100 test set. Qualitative examples and a cross-attention visualization are also included.

---

## Dataset

### ParsiNLU English–Persian Translation

The primary dataset is:

`persiannlp/parsinlu_translation_en_fa`

It contains approximately 1.62M English–Persian training pairs and integrates several sources, including:

- Mizan
- TEP
- Global Voices
- QQP

Dataset splits:

| Split | Examples |
|---|---:|
| Train | 1,621,665 |
| Test | 48,359 |
| Validation | 2,137 |

For this experiment, a subset of **20,000 training examples** and **1,000 test examples** was randomly selected using a fixed seed.

### OPUS-100

An additional external evaluation set was taken from:

`Helsinki-NLP/opus-100` — `en-fa`

A subset of **500 test examples** was used for external evaluation.

---

## Model

A pretrained multilingual sequence-to-sequence Transformer was fine-tuned for English-to-Persian translation.

The tokenizer uses SentencePiece subword tokenization and supports Persian generation through the `pes_Arab` language token.

### Training Configuration

```text
Training examples:       20,000
Evaluation examples:     1,000
OPUS-100 examples:       500

Batch size:               16
Epochs:                   2
Learning rate:            3e-5
Maximum sequence length: 64
Precision:                FP16 when CUDA is available
Random seed:              fixed