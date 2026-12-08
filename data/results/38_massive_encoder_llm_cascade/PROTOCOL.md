# Probe 38: small encoder, language model and cascade on MASSIVE intents in five languages

Written 8 December 2026 before any model was run on the test sample. Question: on a public 60-intent task in English, German, French, Spanish and Italian, how does (a) a frozen multilingual embedder with a logistic-regression head, (b) a hosted language model asked zero-shot with the label list, and (c) a cascade that sends the encoder's least confident decisions to the language model compare in accuracy and in language-model calls? The research dossier (`research/nlp-after-llms.md`, section 5) found no such comparison for German, French, Spanish and Italian, and no paper that measured a cascade.

**Data.** MASSIVE 1.1 (FitzGerald et al., Amazon; https://github.com/alexa/massive; dataset card license CC BY 4.0), file `amazon-massive-dataset-1.1.tar.gz` (40,251,390 bytes, SHA-256 `4cba5faa11c71437928e17cb1b9b3d8b8e727e7ea363a3a9a8045e19c0491577`), locales en-US, de-DE, fr-FR, es-ES, it-IT. Each locale has 11,514 train, 2,033 dev and 2,974 test utterances with 60 intents; ids and intents are identical across locales (checked), so the test items are the same in every language.

**Test sample.** 500 test ids drawn once with `random.Random(0)` from the 2,974, the same ids in all five languages. Per-language comparisons are paired on item. Languages are not independent of each other (same items), so no pooled interval is reported.

**Arms.**
1. `encoder`: `intfloat/multilingual-e5-small` (118M parameters, MIT license, checked on the Hugging Face API 8 December 2026), frozen, input prefixed `query: `, L2-normalized embeddings, scikit-learn logistic regression (`C` chosen from 1, 10, 100 on dev accuracy) trained on the language's own full train split. The head is trained on train only; dev is for `C` and for the cascade threshold.
2. `encoder600`: the same with 10 training utterances per intent (600 in total, `random.Random(1)`), to show the label-budget axis.
3. `llm`: Claude Haiku through the Claude Code command line (`claude -p --model haiku`, no tools, empty working directory, as in probes 31 and 34), temperature at the service default, one call per utterance. Prompt in English, the utterance in the test language, the 60 intent names as a closed list, reply with the label only. No examples. A reply outside the list counts as wrong and is reported as invalid.
4. `cascade`: use the encoder's answer when its top probability is at or above a threshold, otherwise the language model's answer. **Primary operating point:** the threshold is the 30th percentile of the encoder's top probability on dev for that language, fixed before the test run. Secondary: escalation rates 10% to 50% in steps of 10 (test-set quantiles), computed by replaying the recorded language-model answers.
5. `random`: escalate a random 30% of items, mean of 200 draws.

**Metrics.** Accuracy with Wilson 95% interval; exact McNemar test and the difference with a paired bootstrap interval (2,000 resamples over items) for encoder against language model per language; language-model calls per 1,000 decisions; invalid-label rate; cost in US dollars from the command line's reported cost.

**Predictions (written now).**
1. `encoder` accuracy is at least 85% in every language.
2. `llm` accuracy is below `encoder` accuracy in every language, by at least 3 points.
3. `llm` accuracy is above `encoder600` in at least 3 of 5 languages.
4. `cascade` at the primary operating point has accuracy at least equal to `encoder` in all five languages and above `llm` in at least 4.
5. English minus the mean of the other four languages is under 3 points for both `encoder` and `llm`.

**Stop rules.** A 20-utterance probe in German first. If more than 1 of 20 replies is invalid, or accuracy is under 50%, the prompt is changed before anything else runs (the change is logged here). Scale in steps: 20 (probe), 100 per language, 500 per language, each only after the previous output was read. If the measured seconds per call times the remaining calls exceeds 90 minutes, reduce the sample and say so.

**Limits stated in advance.** MASSIVE is machine-assisted translation of an English assistant corpus, so it is cleaner than customer messages. The language model sees no examples, so this is a no-labels language model against a 11,514-label encoder, not a tuned language model. The encoder is a frozen embedder with a linear head, not a fine-tuned encoder. One hosted model. 500 items give intervals of about plus or minus 3 points near 85%.

**Amendment 8 December 2026, 11:35 (before any test result was read).** `encoder600` takes 10 utterances per intent, or all of them where an intent has fewer than 10 in the train split. The first run stopped on this (`random.sample` on a smaller population); no accuracy had been computed.

**Addendum 8 December 2026, after the main results were read (exploratory, not pre-registered).** `budget_curve.py` trains the same head on k labeled utterances per intent (k = 10, 25, 50, 100, 190; all of an intent's utterances where it has fewer) with 3 random subsets each, C fixed at 10 (not tuned), and scores the same 500 test items. Purpose: locate where the encoder overtakes the zero-shot language model, which the main run bracketed between 10 and about 190 labels per intent.
