# Probe 37: topic shares in ACL Anthology main-track papers, 2017 to 2026

Run 8 December 2026 with `analyze.py` (output in `analysis.out` and `shares.json`), `plot.py` (figure). Protocol and predictions in `PROTOCOL.md`, written before the first count. Data manifest in `MANIFEST.md`.

![shares and counts](topic_shares.png)

## Result (main track of ACL, EMNLP, NAACL, EACL; share of papers with an abstract, Wilson 95%)

| Year | Papers | parsing | named entities | sentiment | machine translation | LLM terms | BERT-family terms |
|---|---|---|---|---|---|---|---|
| 2017 | 863 | 13.8% (11.6 to 16.3) | 3.4% | 6.7% | 11.5% | 0.0% | 0.0% |
| 2018 | 1,257 | 10.9% (9.3 to 12.7) | 3.4% | 6.6% | 11.1% | 0.0% | 0.4% |
| 2021 | 2,359 | 5.8% (5.0 to 6.9) | 3.8% | 4.7% | 9.3% | 1.1% (0.8 to 1.6) | 18.1% |
| 2022 | 1,965 | 5.6% (4.7 to 6.8) | 3.9% | 3.4% | 8.1% | 4.6% (3.8 to 5.7) | 19.7% |
| 2023 | 2,400 | 3.8% (3.1 to 4.7) | 3.3% | 3.3% | 6.2% | 23.1% (21.5 to 24.9) | 14.7% |
| 2025 | 4,197 | 1.0% (0.7 to 1.3) | 0.9% | 1.5% | 2.8% | 71.7% (70.3 to 73.0) | 2.1% |
| 2026 (to 8 Dec) | 5,437 | 1.2% (0.9 to 1.5) | 0.5% | 1.0% | 1.6% | 68.8% (67.6 to 70.1) | 1.0% |

Counts of papers (main track): parsing 119 (2017), 162 (2019), 111 (2022), 42 (2025); machine translation 99, 191, 160, 117; LLM terms 0, 2, 91, 3,009. The full table with every interval, the main-plus-Findings series and title-only counts are in `analysis.out` and `shares.json`.

## Predictions

1. LLM share under 1% before 2022 and above 20% in 2025: **half failed.** 2021 is 1.1% (0.8 to 1.6), not under 1%; 2025 is 71.7%.
2. Parsing share in 2025 under half its 2018 value: **held** (1.0% against 10.9%).
3. NER, sentiment and MT shares lower in 2025 than 2018: **held** (0.9% against 3.4%; 1.5% against 6.6%; 2.8% against 11.1%).
4. BERT-family terms peak in 2020 to 2022: **held** (peak 19.7% in 2022; the 2020, 2021 and 2022 intervals overlap).

## What it says

- **The share of the four classic topics fell before ChatGPT and fell further after it.** Parsing went from 13.8% (2017) to 5.6% (2022) to 1.0% (2025). Machine translation went 11.5%, 8.1%, 2.8%. A drop that starts in 2017 supports the research dossier's reading that the break is BERT and pretraining, with LLMs adding a second drop.
- **Counts and shares tell different stories before 2022.** Parsing papers numbered 119 in 2017, 162 in 2019 and 111 in 2022, while the total grew from 863 to 1,965. The pre-2022 share decline is mostly a larger denominator. After 2022 the count falls too: 42 parsing papers in 2025 out of 4,197.
- **"LLM terms" counts mentions, not topics.** 71.7% of 2025 main-track papers mention an LLM term in the title or abstract (3,009 papers). A paper that evaluates an LLM on a classic task counts in both rows, so the classic-topic shares do not show that those tasks stopped being studied with LLMs.

## Limits

- Venue mix changes the totals. NAACL did not meet in 2020, EACL is biennial, and 2026 holds whatever the Anthology had on 8 December (ACL and EMNLP 2026 are in, 5,437 papers, more than 2025). Shares are steadier than counts.
- 2016 is excluded: 1 of 790 main-track papers has an abstract in the file. 2021 Findings has 48% abstract coverage and is not used in the main series.
- English keywords; a paper that uses a parser as a tool counts as parsing; share of papers is not share of effort or of citations.
- Main track only. Jurgens (arXiv 2607.02416) reports established authors moving to Findings, so main-track topic shares can differ from field-wide shares; the main-plus-Findings series in `shares.json` differs from the main series by at most 0.5 points for parsing, NER, sentiment and MT in 2022 to 2025, and by up to 1.7 points for LLM terms.
- One regex per topic, not validated against hand labels. The numbers are keyword shares, not a topic model.
