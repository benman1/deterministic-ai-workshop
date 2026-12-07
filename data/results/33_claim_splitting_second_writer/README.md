# Probe 33: claim splitting with a second writer, pronouns and folded-in claims (6 December 2026)

Probe 29 used one author's template answers. This probe re-words the 39 round-1 groups with a second writer (Claude Haiku, `claude -p`, empty working directory, no tools) in three styles and scores them the same way (MiniCheck-RoBERTa-Large, minimum claim score, flag below 0.5). `PROTOCOL.md` was written before any answer was written, with two predictions and kill criteria.

## What was run
- `write_answers.py`: for each group and style, the answer text plus the claims as self-contained sentences (the oracle claims). Styles: `paraphrase` (free wording), `pronoun` (one sentence per claim, each later sentence starts with "It", "That", "Those" and so on), `implied` (each claim folded into advice or a consequence, no greeting or sign-off). A text is kept only if every number of every claim appears in the answer and the style check passes (pronoun: a referring word opens every later sentence; implied: no greeting or closing phrase). All 117 group-styles passed on the first or second try; none dropped.
- `prepare.py` pairs each text with the clean and the bad context of probe 29: 234 answers.
- `run_claim_split.py` (copy of probe 29's, on the Hetzner box, Qwen3-1.7B Q8_0 for the claim list) -> `scores.jsonl`. The run stalled once at 176 of 234 because llama-server's prompt cache had grown to 3.9 GB on a 7.7 GB box; I restarted the server with `--cache-ram 0` and resumed (scores are per answer, so nothing was recomputed).
- `analyze.py` -> `analysis.out`.

## Result (AUROC, 95% bootstrap over groups)
| Style | Whole answer | Sentence split | Qwen claim list | True claims (oracle) |
|---|---|---|---|---|
| All 234 answers | 0.819 (0.775 to 0.859) | 0.892 (0.856 to 0.925) | 0.898 (0.864 to 0.930) | 0.945 (0.920 to 0.969) |
| Paraphrase | 0.857 | 0.919 | 0.928 | 0.940 |
| Pronoun | 0.886 | 0.941 | 0.946 | 0.949 |
| Implied | 0.702 (0.615 to 0.797) | 0.828 (0.754 to 0.907) | 0.834 (0.763 to 0.906) | 0.947 (0.903 to 0.985) |

Probe 29 on the template answers: 0.873, 0.946, 0.949, 0.954.

- Splitting still beats the whole answer in every style: sentence split minus whole +0.074 overall (+0.028 to +0.121), +0.063 on paraphrase (-0.003 to +0.131), +0.053 on pronoun (-0.010 to +0.117), +0.127 on implied (+0.006 to +0.245). The per-style intervals are 39 groups wide.
- The language-model claim list does not beat the sentence split on any style: +0.006 overall (-0.002 to +0.016), +0.005 on pronoun, +0.006 on implied (-0.020 to +0.038). Prediction 2 (it would win on pronouns and implied claims) is dead. It does not restate referents: its claim count is right on 78 of 78 paraphrase answers but too high on 23 of 78 implied answers (it lists the advice as claims).
- Prediction 1 (splitting loses its advantage on pronoun and implied answers) is also wrong: the gap over the whole answer is as large or larger. What the wording costs is the absolute level: on implied answers every non-oracle method falls (sentence split 0.828 against the oracle's 0.947) and 95% of supported answers are flagged at 0.5 by both splitters (oracle claims: 46%).
- The oracle claims (self-contained sentences) stay at 0.94 to 0.95 in every style. The headroom is in producing self-contained claims from the answer, and a 1.7B model prompted to list claims does not do that.

## Limits
A second LLM writer is still an LLM; the same 39 Meridian fact groups; labels by construction (the writer is told which facts to state; only the numbers and the style are checked, plus I read 12 pronoun and implied answers while probing the writer prompt); the pronoun answers are forced (some read as awkward, "That package's balance falls due"); no real answers. Intervals per style rest on 39 groups.
