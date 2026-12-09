# Probe 38: small encoder, language model and cascade on MASSIVE intents in five languages

Run 8 December 2026. Protocol and predictions written first: `PROTOCOL.md` (one amendment, logged). Code: `prepare.py`, `encode.py` (ran on a Linux server, see `MANIFEST.md`), `llm_record.py`, `analyze.py`. Output: `analysis.out`, `results.json`, `llm_answers.jsonl` (2,500 recorded answers), `probs_*.npz`. Step-100 output kept in `analysis_step100.out`.

## Result (500 test utterances per language, the same items in every language; Wilson 95% intervals)

| Language | Encoder, all 11,514 labels | Encoder, 600 labels | Language model, no examples | Cascade (28% escalated) | Random escalation, same count |
|---|---|---|---|---|---|
| English | 85.4% (82.0 to 88.2) | 75.0% | 83.0% (79.5 to 86.0) | 86.4% (83.1 to 89.1) | 84.6% |
| German | 84.0% (80.5 to 87.0) | 66.6% | 79.2% (75.4 to 82.5) | 85.4% (82.0 to 88.2) | 82.6% |
| French | 85.6% (82.3 to 88.4) | 72.0% | 81.0% (77.3 to 84.2) | 86.2% (82.9 to 88.9) | 84.4% |
| Spanish | 86.6% (83.3 to 89.3) | 70.6% | 78.4% (74.6 to 81.8) | 85.6% (82.3 to 88.4) | 84.4% |
| Italian | 84.2% (80.7 to 87.1) | 71.0% | 82.0% (78.4 to 85.1) | 87.2% (84.0 to 89.8) | 83.6% |

Encoder minus language model, paired bootstrap 95% interval and exact McNemar test: English +2.4 points (-0.8 to +5.6, p 0.18); German +4.8 (+1.0 to +8.6, p 0.02); French +4.6 (+0.8 to +8.2, p 0.02); Spanish +8.2 (+4.8 to +11.6, p under 0.001); Italian +2.2 (-1.2 to +5.6, p 0.26). The cascade escalates the encoder's least confident 30% on the development set (27% to 30% on test). It sits 0.6 to 3.0 points above the encoder in four languages and 1.0 below it in Spanish; every cascade interval overlaps the encoder's. Against random escalation of the same number of items the cascade is 1.8 to 3.6 points higher in all five languages (no paired test run). Invalid language-model replies (label outside the list, counted wrong): 2, 6, 2, 6, 2 of 500. Cost reported by the command line: $0.111 to $0.113 per 500 calls (about $225 per million calls, for this prompt with 60 labels), 2.3 to 2.9 s per call. The encoder runs on CPU at about 40 texts per second on a loaded laptop.

## Predictions

1. Encoder at least 85% in every language: **failed** (German 84.0%, Italian 84.2%).
2. Language model below encoder by at least 3 points in every language: **failed** (English 2.4, Italian 2.2; German, French and Spanish hold).
3. Language model above the 600-label encoder in at least 3 of 5 languages: **held** (5 of 5, by 8 to 13 points).
4. Cascade at least equal to the encoder in all five and above the language model in at least 4: **half failed** (above the language model in 5 of 5; below the encoder in Spanish).
5. English minus the mean of the other four languages under 3 points: **held** (encoder +0.3, language model +2.8).

## What it says

- **The encoder matches or beats a zero-shot hosted model in all five languages, and the gap is outside noise in three (German, French, Spanish).** The encoder needed 11,514 labeled examples per language; the language model needed none, which is what the 600-label column shows: with 10 labels per intent the language model wins by 8 to 13 points.
- **The language model loses more outside English (79 to 82% against 83%).** The English-to-others gap is 2.8 points for the language model and 0.3 for the encoder. Both are below the 3-point threshold set in advance, and with 500 items per language no single language difference is outside noise.
- **The cascade gains 1 to 3 points over the encoder in four languages while calling the language model for about 28% of items.** That is a gain the intervals do not separate from zero. The firmer result is against random escalation: confidence picks better items than chance.

## Limits

- MASSIVE is a translated assistant corpus, cleaner than real messages. One hosted model, no examples in the prompt, 60 labels listed in English. A prompt with examples would likely score higher; this is the no-labels baseline.
- The encoder is a frozen multilingual embedder with a linear head, not a fine-tuned encoder. It was trained on the full train split of each language.
- The same 500 items appear in every language, so language rows are not independent and no pooled interval is given.
- Embeddings ran on a Linux server (torch 2.15.0, sentence-transformers 6.3.0), not the laptop's pinned versions.
- Cascade threshold fixed on dev before the test run; the escalation curve (10% to 50%) is in `analysis.out`, and was not used to choose a threshold.
