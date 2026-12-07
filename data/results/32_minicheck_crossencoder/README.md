# Probe 32: a support checker added to the cross-encoder score (outline entry 4.3d; 6 December 2026)

Question: when a small model answers from the best retrieved passage, does MiniCheck-RoBERTa-Large added to the cross-encoder relevance score separate bad answers from good ones better than either alone? The protocol (`PROTOCOL.md`) was written before any answer was generated.

## What was run
- `questions.json`, `passages.json`: the 197 Meridian questions of notebook 15 (115 answerable, 82 unanswerable) with their reranked top document and cross-encoder probability `rel_top`, and the 31 documents.
- `gen_answers.py` (Hetzner box): Qwen3-1.7B (Q8_0, llama.cpp, thinking off, temperature 0) answers from the top passage only, or replies "The documents do not say." Output `answers.jsonl`, `gen.log`. 69 of 197 answers were refusals (released by a rule, not scored); 128 were not.
- `score_minicheck.py` (Hetzner box): MiniCheck P(supported) of (passage, answer) into `mc.jsonl`.
- `judge.py`: Claude Haiku labels each non-refusal answer to an answerable question correct or incorrect against the gold document (92 good, 19 bad). Non-refusal answers to unanswerable questions are bad by construction (17). `labels.jsonl`. 36 bad answers in 128.
- `analyze.py` -> `analysis.out`: AUROC with a bootstrap over answers; the combined score is a logistic regression on logit(mc) and logit(ce), out-of-fold over five folds repeated with 20 seeds.

## Result (primary labels)
| Score | AUROC (95% bootstrap) | Bad answers caught when 90% of good pass |
|---|---|---|
| Cross-encoder relevance alone | 0.732 (0.633 to 0.821) | 15/36 |
| MiniCheck alone | 0.816 (0.719 to 0.897) | 19/36 |
| Combined | 0.825 (0.731 to 0.912) | 24/36 |

Combined minus MiniCheck: +0.010 (-0.034 to +0.052). The interval includes zero, so the pre-set kill criterion fires: the cross-encoder adds nothing detectable to MiniCheck. Combined minus cross-encoder: +0.092 (+0.002 to +0.184) on the primary labels and +0.060 (-0.022 to +0.152) when four judged-bad answers I read as acceptable are relabeled (e08, e11, e14, x001), so MiniCheck's gain over the cross-encoder alone is not robust to a four-answer label change either. The catch rates at 10% false alarms favor the combination (24 of 36 against 19) but their Wilson intervals overlap (0.50 to 0.80 against 0.37 to 0.68).

## Hand check of the judge
I read all 19 judged-bad answers and 6 judged-good ones. I read 15 of the 19 bad labels as right (wrong values such as 7 kg for 8 kg, "yes" for a Basic-fare refund, claims about another city's sights) and 4 as debatable (e14 answers with the Schengen rule instead of naming Norway, e11 lists excursions consistent with the document, e08 says "depending on your fare class", x001 says the passage does not mention buses, an unlisted refusal wording). The six good answers look correct. The relabeled analysis is in `analysis.out`.

## Limits
197 questions from one author, 31 documents, one small generator, 128 scored answers, 36 bad of which 17 are unanswerable-question answers bad by construction (their mean MiniCheck score is 0.47, so MiniCheck passes about half of the answers that invent a fact the corpus does not hold); the answerable labels come from a Haiku judge I corrected in four cases; out-of-fold fits ignore the variation of the fit in the bootstrap. Refusal handling by an exact-match rule releases an answer that refuses in other words (x001).
