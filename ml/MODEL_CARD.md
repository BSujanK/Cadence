# Model card: comment tone and grammar

Cadence trains two small models of its own. The tone classifier labels a written student reply as Negative or Positive, or leaves it as Uncertain. The grammar tagger proposes at most one word change in a sentence of the teacher's speech. Both are rough aids for a teacher to check. Neither measures how a student feels.

Both run on the CPU as int8 ONNX. Their files are copied into `weights/tone` and `weights/tagger` by hand, and models.lock pins the SHA-256 of each.

## Comment tone

[microsoft/deberta-v3-base](https://huggingface.co/microsoft/deberta-v3-base) (MIT) with a three-way head, trained by `ml/kaggle/tone/train.py` on 21,520 rows: 13,065 from [DynaSent](https://github.com/cgpotts/dynasent) round 2 (CC BY 4.0, Potts and others) and 8,455 synthetic lesson comments written by Gemma 4 12B (Apache 2.0). Three epochs, maximum 128 tokens. The mix and seed were chosen on 150 validation comments.

A reply gets a label only if the top probability is at least 0.75, the reply has at least three words and the label is not Neutral.

| Set | n | Macro-F1 | 95% interval |
|---|---|---|---|
| Test, one look on 2026-12-24 | 300 | 0.865 | 0.828 to 0.902 |
| Test, comments marked hard | 84 | 0.732 | |
| Test, the head it replaced | 300 | 0.493 | 0.437 to 0.542 |
| Validation, int8 as shipped | 150 | 0.921 | 0.872 to 0.960 |

On the test set the rule above showed a label for 57.0% of comments, and 95.9% of those labels were right. F1 by class was 0.851 Negative, 0.917 Positive and 0.828 Neutral. Median time was 45.9 ms per comment on the laptop CPU.

Int8 costs accuracy: the same model in fp32 scored 0.946 on validation, and int8 agreed with it on 93% of validation comments.

## Grammar tagger

[google/electra-base-discriminator](https://huggingface.co/google/electra-base-discriminator) (Apache 2.0) as a token classifier over 20 labels, trained by `ml/kaggle/grammar/tagger.py` on 52,716 sentences from the [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/license.shtml) (CC BY 4.0, the AMI Consortium), giving 105,255 rows with and without an injected error. A change is proposed when its probability is at least 0.8, a threshold chosen on validation. Swaps among this, that, these and those are switched off. `explain.grammar_edit` then accepts or rejects the change.

The test set is 300 AMI sentences from meeting series kept out of training, plus hand-corrupted copies. One look on 2026-12-24:

| Measure | This tagger | Tagger it replaced |
|---|---|---|
| Errors fixed, of 129 | 92 (0.713, 0.636 to 0.791) | 91 (0.705, 0.628 to 0.783) |
| Natural sentences flagged, of 300 | 5 | 4 |
| Wrong edits | 0 | 0 |
| Errors already present in the speech fixed, of 10 | 7 | 4 |

The two taggers tie within noise (difference in errors fixed +0.008, 95% interval -0.070 to +0.093). On validation this one fixed 56 of 65 errors with 2 flags and no wrong edit.

## Limits

- The tone test and validation comments were written and labelled by Claude models, to a written guideline the comments were made to fit. No real student comment was scored. Expect lower accuracy in a classroom, and check it there before relying on the tones.
- Most of the grammar errors in the test were put there by hand. The real ones number 10.
- AMI is adults in design meetings, not teachers in lessons.
- The tagger only swaps am, is, are, was, were, has, have, do, does, a and an, or adds or removes -s and -es.

## Reproduce

Do not score `test300.json` again. Each set has had its one look, recorded in `ml/kaggle/LEDGER.md`. The validation numbers come from:

~~~
python -m ml.tone_eval ml/kaggle/tone/validation150.json work/tone-validation.json
python -m ml.grammar_eval --set ml/kaggle/grammar/validation150.json work/grammar-validation.json
~~~
