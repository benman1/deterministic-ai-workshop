# Claim splitting: does checking each claim beat checking the whole answer? (4 December 2026)

Follow-up to notebook 17 (`17_grounding_checkers`). Notebook 17 scores one claim against one passage. Here an answer holds two to four claims and one of them may be unsupported.

## What was run
- `build_answers.py` makes `answers.json`: 312 answers from the 118 Meridian claim pairs of notebook 17 (two doubtful pairs dropped there). Four rounds, each a different shuffle, 39 groups of two, three or four claims per round. Every group is built twice with the same words: **clean** (the context holds the current passage of every claim) and **bad** (one claim unsupported: the context holds that claim's stale passage, or leaves its passage out). In half the groups two neighbouring claims are joined into one sentence with a semicolon. 156 bad and 156 clean answers.
- `run_claim_split.py` scores every answer four ways with one checker, MiniCheck-RoBERTa-Large (MIT licence), taking the minimum claim score as the answer's score:
  - `whole`: the whole answer as one claim, one pass.
  - `rule`: split on sentence-ending punctuation, one pass per sentence.
  - `llm`: Qwen3-1.7B (Apache 2.0, Q4_K_M, llama.cpp, 2 threads, thinking off, temperature 0) lists the claims, one pass per listed claim.
  - `gold`: the true claims, one pass each. This is what a perfect splitter would give.
- `analyze.py` writes `analysis.out`; `make_figure.py` writes `claim_splitting.png`. `scores.jsonl` holds one line per answer; `run1.log` and `run2.log` are the run logs (round 1 first, then rounds 2 to 4 resuming).
- Ran on the Hetzner box (4 cores). Another session's CPU loops shared the box during round 1 (load average 8 to 10), so the first answers took 30 to 75 seconds of generation; later ones about 6 seconds (load about 3).

## Result (all 312 answers; 156 bad, 156 clean)
| Method | Bad answers caught at 0.5 | Supported answers flagged at 0.5 | AUROC (bootstrap over groups) | Caught at 10% false alarms | Median seconds per answer |
|---|---|---|---|---|---|
| Whole answer | 151/156 (0.968) | 103/156 (0.660; 0.58 to 0.73) | 0.873 (0.834 to 0.909) | 103/156 (0.660; 0.58 to 0.73) | 0.58 |
| Sentence split | 156/156 | 76/156 (0.487) | 0.946 (0.924 to 0.966) | 121/156 (0.776; 0.70 to 0.83) | 1.22 |
| Qwen3-1.7B claim list | 155/156 | 64/156 (0.410; 0.34 to 0.49) | 0.949 (0.927 to 0.968) | 130/156 (0.833; 0.77 to 0.88) | 8.15 (generation 6.60) |
| True claims (oracle) | 156/156 | 64/156 (0.410) | 0.954 (0.933 to 0.972) | 130/156 (0.833) | 1.48 |

- Splitting beats the whole answer. AUROC difference sentence split minus whole +0.073 (95% 0.045 to 0.104), Qwen list minus whole +0.076 (0.045 to 0.107). In each of the four rounds alone (78 answers, no claim reused inside a round) the whole answer scores lowest, tied with the Qwen list in round 1: AUROC 0.926, 0.887, 0.842, 0.843 against 0.926 to 0.972 for the splitters; the whole answer was the only correct method on 0 or 1 answers per round against 5 to 16 answers for each splitter (exact McNemar p 0.062 in round 1, 0.004 or lower in rounds 2 to 4, uncorrected).
- The Qwen list ties the sentence split on AUROC (difference +0.003, -0.008 to +0.012) and equals the true-claims oracle at 10% false alarms (130 of 156 both). It lowers false alarms at 0.5 (0.410 against 0.487). It costs 8.15 s against 1.22 s per answer here, under shared load.
- The Qwen list found the right number of claims on 254 of 312 answers (too few on 54, too many on 4) and kept every number of the answer on 312 of 312. The sentence split found the right number on 152 of 312 and was never over-split; its 160 misses are the semicolon-joined sentences.
- Every method flags many supported answers at the checker's 0.5 cutoff (41% to 66%). One supported claim scores below 0.5 in 81 of 468 cases (17.3%; Wilson 0.14 to 0.21), and an answer is flagged when any claim does, so the rate rises with the number of claims (whole answer 0.48, 0.75, 0.75 for two, three, four claims). Notebook 17's own Meridian run had MiniCheck below 0.5 on 28 of 118 supported claims (23.7%). A threshold set on supported answers is needed: set on rounds 1 and 2 to pass 90% of supported answers and applied to rounds 3 and 4, the whole answer caught 55/78 (0.705; false flags 11/78), the sentence split 70/78 (0.897; 14/78), the Qwen list 67/78 (0.859; 10/78).

## Limits
- One writer built the claims (an LLM, for notebook 17) and the answers are templates: one fact per claim, one-sentence passages, one unsupported claim per bad answer. No coreference ("it", "that fare"), no implied claims, no paraphrase of a whole passage.
- Rounds 2 to 4 reuse the claims of round 1 in new groups. Intervals and McNemar p-values computed over all 312 answers are too narrow; the bootstrap resamples groups, not claims. The per-round rows are the conservative reading.
- One checker. MiniCheck was trained on sentence-level claims, so the whole answer is a poor input for it; a checker made for long hypotheses could narrow the gap.
- The 0.5 cutoff is the checker's own. Tuned thresholds were set on answers of the same claims.
- Timing is one machine, 4 cores, shared with another session's load, one run. The claim list ran at 2 threads.
- The RAG book's evaluation chapter cites Zhang (arXiv 2603.28005, not opened by us) as finding that claim splitting does not consistently beat one overall verdict. This run, on this checker and these answers, finds a consistent gain.

Model files copied to the server for the run were removed afterwards (2.5 GB); rerun needs them downloaded again (`lytang/MiniCheck-RoBERTa-Large` revision `refs/pr/1`, `unsloth/Qwen3-1.7B-GGUF` Q4_K_M).
