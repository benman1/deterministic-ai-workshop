# Probe 32 protocol (written 6 December 2026, before any answer was generated or scored)

Question (outline entry 4.3d): when a small model answers from the best retrieved passage, does a support checker (MiniCheck-RoBERTa-Large, 770M) added to the cross-encoder relevance score separate bad answers from good ones better than either alone?

Data: the 197 Meridian questions of notebook 15 (115 answerable, 82 unanswerable; the 10 agent-only questions are left out as in notebook 15), their reranked top document (`rerank[0]`) and cross-encoder probability `rel_top` from `data/results/15_similarity_vs_relevance/scores_extended.jsonl`.

Answer: Qwen3-1.7B (Q8_0, Apache 2.0, llama.cpp, thinking off, temperature 0) answers from the top passage only. Prompt: answer from the passage, or reply exactly `The documents do not say.` if it does not contain the answer.

Rule before the model: a reply that is the exact refusal sentence is released without a check (a refusal cannot be unsupported). Refusals are counted, not scored.

Label (positive class, "bad answer"): a non-refusal answer that a judge (Claude Haiku, one call per answer, shown the question, the gold document text and the answer; for an unanswerable question every non-refusal answer is bad by construction, no judge needed) marks as not correct. The judge sees the gold document, not the passage the generator saw. I read 25 judged answers by hand before scoring and report the disagreements.

Scores, lower = more likely bad: `mc` = MiniCheck P(supported) of (top passage, answer); `ce` = `rel_top`. Combined: logistic regression on `mc` and `ce` (logit-transformed), out-of-fold over five folds grouped by question, so every answer is scored by a model that did not see it. Reported: AUROC of `mc`, `ce`, combined, with a 1,000-resample bootstrap over questions; the catch rate at the threshold that passes 90% of good answers.

Kill criterion: the idea is dead if the 95% bootstrap interval of AUROC(combined) minus AUROC(mc) includes zero, and dead as a two-signal gate if the same holds against AUROC(ce).

Limits stated in advance: 197 questions, one author's questions, a 31-document corpus, one generator, a Haiku judge for the labels, and the passage the generator saw is the reranked top document (sometimes the wrong one, which is part of what the cross-encoder score is for).
