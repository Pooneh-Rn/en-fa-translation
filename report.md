# Fine-Tuning an English-to-Persian Transformer with Persian Normalization

## 1. Problem & Data

The task is to fine-tune a pretrained Transformer for English-to-Persian translation and investigate whether normalization of Persian script improves translation quality. I used the ParsiNLU English–Persian translation dataset, which integrates multiple sources including Mizan, TEP, and Global Voices. The dataset contains approximately 1.62M training pairs, 48k test pairs, and 2k validation pairs. For training speed, I used a fixed-seed random subset of 20,000 valid training pairs and evaluated on 1,000 examples from the ParsiNLU test split. The goal here was not to maximize absolute translation quality, but to study the effect of Persian normalization and examine the model's translation behavior.

The training subset contains examples from several categories. In the sampled 20,000 training pairs, Mizan dominates with 12,456 examples, followed by TEP with 7,429 examples, while Global Voices and QQP contribute 110 and 5 examples respectively. This makes the training data heavily literary/textbook-oriented, with smaller contributions from other domains.

I also used OPUS-100 English–Persian as an additional external evaluation source. I randomly selected 500 examples from its test split and used them as an external evaluation set. This provides a second perspective on how the fine-tuned models behave on English–Persian material from a different corpus.

The translation model was initialized from a pretrained multilingual Transformer checkpoint supporting Persian generation. The tokenizer uses SentencePiece subword tokenization, with Persian generation forced through the `pes_Arab` language token.

## 2. Method

I fine-tuned the same pretrained sequence-to-sequence Transformer twice, changing only the representation of the Persian training targets. The first model was trained on the original Persian targets, while the second was trained on normalized Persian targets. Both models used the same 20,000 English–Persian training pairs, the same tokenizer, the same maximum sequence length of 64 tokens, the same random seed, and the same training configuration.

The training setup used a batch size of 16, two epochs, and a learning rate of `3×10⁻⁵`. Training was performed with FP16 when CUDA was available. Both models completed 2,500 optimization steps.

The Persian normalization pipeline addressed several common inconsistencies in Persian text. Arabic and Persian variants of letters were unified, Arabic-Indic digits were converted to Persian digits, Arabic diacritics were removed, and common zero-width non-joiner patterns were normalized. In particular, the pipeline converts Arabic Yeh (`ي`) and Alef Maksura (`ى`) to Persian Yeh (`ی`), Arabic Kaf (`ك`) to Persian Kaf (`ک`), and standardizes common uses of ZWNJ in prefixes such as `می`/`نمی` and plural suffixes such as `ها`.

This preprocessing was not merely cosmetic: among the 20,000 training sentences, 5,571 contained at least one Arabic Yeh and 1,019 contained at least one Arabic Kaf. Overall, 6,329 sentences — 31.6% of the training subset — were changed by the normalization function. The number of unique tokenizer subwords also decreased from 6,315 in the raw text to 5,773 after normalization, while mean subword length decreased slightly from 17.17 to 16.94 tokens per sentence.

For evaluation, I calculated both BLEU and chrF. Each model was evaluated twice: once against the original Persian references and once after applying the same normalization procedure to both hypotheses and references. This separates the effect of the training representation from the effect of inconsistent Persian surface forms during evaluation.

## 3. Original Contribution

My original contribution was a Persian-script normalization study designed to test whether reducing orthographic variation improves English-to-Persian translation.

The hypothesis was that inconsistent use of Arabic versus Persian Unicode characters and inconsistent ZWNJ usage would make the learning problem unnecessarily difficult. Two visually similar forms can correspond to different Unicode characters, meaning that the tokenizer may treat them differently even though they represent the same Persian character. I therefore expected normalization to reduce unnecessary vocabulary variation and potentially improve translation quality.

To test this, I trained two otherwise identical models: one on raw Persian targets and one on normalized Persian targets. I then evaluated both models under both raw and normalized scoring conditions. This creates an explicit ablation:

- **RAW → RAW:** raw targets during training, raw references during evaluation.
- **RAW → NORM:** raw targets during training, normalized hypotheses/references during evaluation.
- **NORM → RAW:** normalized targets during training, raw references during evaluation.
- **NORM → NORM:** normalized targets during training and normalized evaluation.

I also included qualitative comparisons between the two models and visualized decoder cross-attention on an English–Persian example to inspect how the Transformer aligns source and target tokens.

## 4. Experiments

Both models were trained on the same 20,000 ParsiNLU training examples for two epochs. Training loss decreased substantially during training for both models.

The raw-target model started at a loss of approximately 3.07 and ended around the 2.6 range. The normalized-target model showed a very similar trajectory, starting at approximately 3.05 and also reaching approximately 2.6 by the end of training. This indicates that both models were learning the translation task, while the normalization change produced only a small difference in training loss.

After training, both models generated translations for the 1,000-example ParsiNLU evaluation subset. I computed BLEU and chrF under both raw and normalized scoring.

The same models were then evaluated on 500 randomly selected OPUS-100 English–Persian test examples. This provided an external evaluation set for comparing behavior beyond the ParsiNLU data used for fine-tuning.

Finally, I examined individual translation examples, generated a cross-attention visualization from the final decoder layer, and tested both models on a new English sentence that was not part of either evaluation set.

## 5. Results & Analysis

### ParsiNLU Evaluation

| Training | Scoring | BLEU | chrF |
|---|---|---:|---:|
| Raw targets | Raw | 3.83 | 21.18 |
| Raw targets | Normalized | **3.97** | **21.72** |
| Normalized targets | Raw | 3.78 | 21.07 |
| Normalized targets | Normalized | 3.90 | 21.61 |

The two models are very close on the ParsiNLU evaluation set. The raw-trained model actually performs slightly better than the normalized-trained model under both scoring conditions. The difference is small: under normalized scoring, BLEU is 3.97 for the raw-trained model versus 3.90 for the normalized-trained model, while chrF is 21.72 versus 21.61.

This means that normalization of the **training targets alone did not produce a measurable improvement** in this experiment. The normalized model learned a slightly different target representation, but this did not translate into higher ParsiNLU BLEU or chrF.

The more noticeable effect appears when normalization is applied during evaluation. For the raw-trained model, BLEU increases from 3.83 to 3.97 and chrF from 21.18 to 21.72. For the normalized-trained model, BLEU increases from 3.78 to 3.90 and chrF from 21.07 to 21.61.

This suggests that Persian orthographic variation itself has a measurable effect on automatic evaluation, even when the underlying translation is reasonably similar.

### OPUS-100 External Evaluation

| Training | Scoring | BLEU | chrF |
|---|---|---:|---:|
| Raw targets | Raw | 5.71 | 25.96 |
| Raw targets | Normalized | 7.66 | 30.48 |
| Normalized targets | Raw | 5.75 | 26.25 |
| Normalized targets | Normalized | **8.05** | **31.23** |

The difference becomes more pronounced on the OPUS-100 evaluation set.

Under raw scoring, the normalized-trained model achieves BLEU 5.75 compared with 5.71 for the raw-trained model. After normalization, however, the normalized-trained model reaches BLEU 8.05 and chrF 31.23, compared with BLEU 7.66 and chrF 30.48 for the raw-trained model.

The largest effect again comes from normalization at evaluation time. For the normalized-trained model, BLEU increases from 5.75 to 8.05 after normalization, while chrF increases from 26.25 to 31.23.

The OPUS-100 results therefore show a slightly different pattern from ParsiNLU: normalized training is marginally better than raw training under raw scoring and produces the strongest result when combined with normalized evaluation.

### Qualitative Translation Examples

One example from the ParsiNLU evaluation set was:

> **English:** Why am I getting wrong answer on SPOJ GSS1?  
> **Reference:** چرا در مورد SPOJ GSS1 جواب اشتباه می گیرم؟  
> **Raw model:** چرا من در مورد سپوج گسس ۱ جواب اشتباهی می گیرم؟  
> **Normalized model:** چرا من در مورد سپوج گسس یک جواب اشتباهی دارم؟

Both models produce understandable Persian and preserve the basic meaning of the question. The raw model translates the proper name "SPOJ GSS1" phonetically as `سپوج گسس ۱`, while the normalized model additionally converts the number to its written Persian form `یک`. The normalized model also changes the final construction from `جواب اشتباهی می گیرم` to `جواب اشتباهی دارم`, which is grammatical but less faithful to the reference.

Another example shows a more severe difference:

> **English:** Surely I would speak to the Almighty,  
> **Reference:** خطایا و گناهانم چقدر است؟ تق...  
> **Raw model:** من حتما با خدای متعال سخن می...  
> **Normalized model:** من حتما با خدای متعال سخن می گویم و می خواهم با خدا بحث کنم.

Here, both models begin with a plausible translation of the English sentence, but the normalized model produces a longer continuation than the reference. This illustrates that the main errors are not limited to character-level differences: the models can also produce additional content or choose a semantically related but non-reference continuation.

A similar pattern appears in the example:

> **English:** And the Earth will shine with the Glory...  
> **Reference:** و زمین به نور پروردگارش روشن...  
> **Raw model:** و زمین با شکوه پروردگارش روش...  
> **Normalized model:** و زمین با شکوه پروردگارش روشن می شود و دفتر اعمال...

The models capture the central meaning involving the Earth becoming illuminated, but both diverge from the reference wording, and the normalized model generates a substantially longer continuation.

![BLEU and chrF comparison for raw and normalized training under raw and normalized scoring](figures/bleu_chrf_comparison.png)

*Figure 1: BLEU and chrF comparison between the raw-target and normalized-target models under raw and normalized evaluation.*

## 6. Attention Visualization

To inspect the translation behavior directly, I extracted the cross-attention weights from the final decoder layer for the normalized-trained model. The attention weights were averaged across decoder attention heads and visualized between English source tokens and Persian target tokens.

![Cross-attention between English source and Persian target tokens](figures/cross_attention_example.png)

*Figure 2: Cross-attention matrix from the final decoder layer, averaged over attention heads.*

The matrix provides a soft alignment between English input tokens and Persian output tokens. Stronger regions indicate source tokens receiving relatively more attention while generating particular target tokens.

The expected pattern is not a perfectly diagonal alignment. English and Persian share a broadly similar subject–object–verb structure in many sentences, but Persian generally places the verb at the end of the clause, while English commonly places it after the subject and before the object. Therefore, translation can require the decoder to attend to source tokens in a different order from the order in which the Persian output is generated.

The attention should also become more diffuse around function words, inflectional information, and constructions where a single English word corresponds to multiple Persian tokens. Persian morphology and clitic-like constructions can result in information being distributed across subwords, while some English words may be omitted, merged, or expressed through a larger Persian phrase.

The "messiest" parts of the matrix are therefore expected around reordered phrases, multi-token translations, and cases where a Persian construction does not correspond to a single English word. Proper names and technical expressions can also produce unusual attention patterns because the model may need to reproduce or transliterate them rather than translate them compositionally.

## 7. Discussion & Observation

**1. Attention gives a soft alignment between source and target words. Given that English and Persian differ in word order and morphology (and Persian is written right-to-left), what alignment structure would you expect the cross-attention matrix to show, and where would it look “messy”?**

I would not expect the English–Persian cross-attention matrix to form a clean diagonal. Translation between the two languages involves word-order changes, particularly because Persian commonly places the verb at the end of the clause. A Persian target token generated near the end of a sentence may therefore attend strongly to an English verb that occurred much earlier in the source sequence.

I would also expect broader attention regions around Persian morphological constructions and multi-token expressions. A single English word may require several Persian subwords, while several English words may correspond to one Persian expression. The attention would therefore look relatively concentrated when there is a straightforward lexical correspondence and more diffuse or scattered when the translation requires reordering, morphological restructuring, or contextual interpretation.

The right-to-left writing direction itself should not be interpreted as causing a special reversed attention pattern. What matters computationally is the token sequence presented to the model; the interesting alignment differences come primarily from linguistic structure rather than the visual direction in which Persian is written.

**2. A purely convolutional seq2seq (no attention) can also translate. What specifically would it lose on long sentences, and why is attention such a natural fit for translation in particular?**

A convolutional sequence-to-sequence model without attention has to compress information from the source sentence into representations that the decoder can use without dynamically looking back at the relevant source positions. As sentences become longer, this makes it harder to preserve and retrieve the exact information needed for a particular part of the translation.

This is especially problematic for translation because different parts of the target sentence depend on different parts of the source sentence. When generating a Persian verb near the end of a sentence, for example, the decoder may need information about an English verb that occurred much earlier, as well as information about the subject and object that determine its appropriate form and meaning.

Attention solves this naturally by allowing each generated target token to access the source sequence dynamically. Instead of forcing the entire source sentence through a single fixed information bottleneck, the decoder can effectively ask, at each generation step, "which parts of the English sentence are relevant right now?" This makes attention particularly well suited to translation, where alignment and reordering between source and target sequences are fundamental parts of the problem.

## 8. Stretch: Translate-Your-Own-Sentence Demo

As a small qualitative demonstration, I tested both fine-tuned models on a new English sentence:

> **English:** The library was quiet, and the old book smelled of dust and time.

Both models generated essentially the same translation:

> **Raw model:** کتابخانه ساکت بود و کتاب قدیمی بوی گرد و غبار و زمان می داد.

> **Normalized model:** کتابخانه ساکت بود و کتاب قدیمی بوی گرد و غبار و زمان می داد.

The translation is fluent and preserves the meaning of the original sentence. The normalized form of the output additionally standardizes the spacing/ZWNJ representation in Persian morphology.

## 9. Limitations & Next Steps

The experiment used only 20,000 training examples out of the approximately 1.62M available ParsiNLU training pairs. This was primarily a computational choice, so the results should be interpreted as the behavior of a relatively small fine-tuning experiment rather than the maximum performance obtainable from the dataset.

The evaluation was also based on a relatively small subset of ParsiNLU and 500 OPUS-100 examples. The qualitative analysis similarly covers only a handful of translations, so individual examples cannot establish a general pattern of model behavior.

The normalization experiment nevertheless shows a clear effect of Persian orthographic representation on automatic evaluation. In particular, applying normalization during evaluation increases both BLEU and chrF, while normalization during training produces only a small difference on the ParsiNLU evaluation set and a modest improvement on OPUS-100.

A natural next step would be to expand the training subset and evaluate the normalization pipeline on a larger and more diverse collection of English–Persian data. Another useful extension would be a more structured error analysis separating lexical errors, word-order errors, morphological errors, proper-name transliteration, idiomatic expressions, and hallucinated or excessively long continuations. This would make it possible to determine more precisely which types of translation errors are affected by Persian normalization and which require improvements to the translation model itself.
