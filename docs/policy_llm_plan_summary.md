# Execution summary: small language models against a refund policy

Plan: `docs/policy_llm_plan.md`. Date: 2026-11-11. Execution stopped because: complete. All 11 tasks (1.1, 1.2, 2.1, 2.2, 3.1, 3.2, 3.3, 4.1, 4.1b, 4.2, 4.3) are `[x]`; none is `[ ]` or `[~]`. Task 3.2 is `[x]` as a partial run, which its acceptance criterion allows (see "What was deferred").

## What was implemented

| Task | Commits | Result |
|---|---|---|
| 1.1 Cases and prompt | `7b5ea66`, `1fd355e`, `7b2db3a`, `9590322`, `1b3eb39`, `0ba6411` | `policy_llm_cases.py` reads notebook 07's code cells and builds 300 cases, each with the plain function's outcome. Z3 agrees with the plain function on 300 of 300. Each of the 8 threshold values has exactly 10 cases with no airline cancellation. The prompt is fixed in `prompt.txt` before any model ran. |
| 1.2 ConstraintBench check | `3ce2ed7`, `cf366d5` | No release of the tasks or verifiers was found. The note names the 21 URLs that were requested. Decision: do not run it. |
| 2.1 Probe | `6add8ce`, `17483ae`, `7749818`, `d1e2a63`, `bd90a72` | `policy_llm_run.py` runs a model over the cases and prints one flushed line per case. Probe: 40 rows. Both Qwen models answered `full` on all 20 cases. The probe led to the extra task 4.1b. |
| 2.2 Stop rule | `98f89d9`, `cd7e1c0`, `0895b69`, `7ade1cd` | The projection for 300 cases on both models was 254.7 minutes (limit 60). The rule fired, so the run was cut to the first 150 cases. |
| 3.1 Full local run | `febc207`, `fa8e2bf`, `4787bf4`, `c256a77` | 300 rows: ids 0 to 149 once for each Qwen model. |
| 3.2 Hosted models (float) | `36a2435`, `ae082a8`, `f8dbfa1`, `3ed2b0b`, `519e2f0`, `42c1894`, `f4dec40`, `a7deca3`, `46a9fd5` | `policy_llm_hosted.py` appended 278 rows for cases 0 to 32. The daily request limit stopped the run. |
| 3.3 49-rule policy (float) | `e2e1c62`, `e20d88e`, `42f24fd`, `16710dc`, `94b0df3`, `f7d2e4d`, `df41647`, `abb7e3a`, `4f4c3fd`, `6d5a902`, `6f48162`, `d6df1ff` | 100 cases of the 49-rule policy on Qwen3-1.7B: 100 rows. |
| 4.1 Analysis | `45a071c`, `3c783ca`, `4af8a57`, `aa05ced` | `policy_llm_summary.py` writes three generated blocks into `data/results/RESULTS_policy_llm.md`. `--check` recomputes them. |
| 4.1b Always-`full` baseline | `7069bee`, `9a56596`, `3fce4a1`, `91133ea` | Replies per outcome word, and accuracy on the 36 cases where `full` is not required. Added after the probe, so not pre-registered. |
| 4.2 Wrong replies read by an AI | `a597e14`, `5d7439a`, `9e0e487`, `c613678` | 20 of 36 wrong replies (0.6B) and 20 of 34 (1.7B) are listed verbatim and read. The notes say an AI read them. |
| 4.3 Passage for the book | `a4ed58f`, `88c40f4`, `b8942bb` | 433-word passage in heading 4.3 of the policy chapter of `DETAILED-OUTLINE.md`, tagged `[A: our run]`. `test_policy_llm_outline.py` checks its figures against the results file and the raw rows. |

### Results, from `data/results/RESULTS_policy_llm.md`

All five-rule figures cover case ids 0 to 149 and say so.

- **Accuracy.** Qwen3-0.6B is right on 114 of 150 (76.0%, Wilson 95% 68.6 to 82.1). Qwen3-1.7B is right on 116 of 150 (77.3%, 70.0 to 83.3). Always answering `full` is right on 114 of 150 (76.0%). The 0.6B equals that baseline, and the 1.7B is 2 cases above it.
- **P1 supported.** The upper end of the 1.7B's interval, 83.3, is below 95%.
- **P2 not supported.** The exact McNemar p is 0.500, on 2 discordant pairs (right only for the 1.7B: cases 111 and 146; right only for the 0.6B: none). No split of 2 pairs can give p below 0.500.
- **P3 supported by the pre-registered rule, for both models, but it does not separate the models from the baseline.** The 0.6B is wrong on 25 of 45 threshold-day cases against 11 of 105 elsewhere (Fisher p = 1.43e-08). The 1.7B is wrong on 25 of 45 against 9 of 105 (p = 1.80e-09). An answer of `full` on every case gives the 0.6B's counts exactly.
- **Where `full` is not required (36 cases).** The 0.6B is right on 0 of 36 (Wilson 0.0 to 9.6). The 1.7B is right on 2 of 36 (5.6%, 1.5 to 18.1).
- **Reading the wrong replies.** All the 0.6B's wrong replies are the single word `full`. Of the 1.7B's 34, 18 are the single word, and 16 are `full` plus text cut at 32 tokens, from four case sentences. No cause is claimed.
- **Hosted models, partial.** 9 models have rows, with n of 33, 32 and 15 (cases 0 to 32). Eight of them are right on 245 of 245 rows. `nvidia/nemotron-3-ultra-550b-a55b` is right on 9 of 33; its other 24 replies are empty because the service returned no text, so they are scored "no outcome" and reported apart. Three models have no row: both gemma models (HTTP 429) and `inkling-2-small` (HTTP 403, not available in this region).
- **49-rule policy, one policy, one model.** Qwen3-1.7B is right on 26 of 100 (26.0%, Wilson 18.4 to 35.4). The always-`full` baseline is also 26 of 100, and the most common word (`partial`) gives 38. On the 74 cases that do not require `full` it is right on 1 of 74 (0.2 to 7.3). 2 replies were cut and score as "no outcome".

Benefit 3 holds for the Qwen models on this prompt: they miss cases that a four-line function gets right. It does not hold for the 8 hosted models that answered, on the 33 cases they saw.

## What was deferred

- **The rest of the hosted run (task 3.2).** Cases 33 to 149 were not asked: 1,072 pairs, about 1,200 requests, which is more than one day's limit of 950 (two days). Command for the next run, after 00:00 UTC: `.venv/bin/python policy_llm_hosted.py --end 150 --daily-limit 950`. It skips the 278 rows it already has. The plan marks 3.2 `[x]` because its acceptance criterion asked for "rows for each model that ran, with n per model; a skipped model is listed with the reason", and that is met. It is a float task, and the study stands without it.
- **The book proposal.** `BOOK-PROPOSAL-Packt.md` was read for a claim the new passage contradicts, and none was found. It was not edited, because task 4.3 names only the outline.
- **Figures outside the generated blocks.** The notes in the results file hold a few figures that no script recomputes: machine load and swap readings, and the interval widths "about 10 points" and 6.8 and 9.7. Decision (e) of task 4.1 records this.

## Issues encountered

- **The 150-case run was still long.** Cases 20 to 149 were projected at 110 minutes. A machine restart cut the first attempt (82 rows were already written). `--resume` skipped them and finished the other 218 rows.
- **A first design edited `qwen_generate.py`.** The NCM results pin that file's commit, so the full suite failed. The edit was reverted, and `policy_llm_run.py` carries its own loader.
- **Hosted daily limit.** The OpenRouter limit stopped the hosted run at case 32. The day's count had to include the earlier study's request logs.
- **The ultra model's empty replies.** Raw requests showed HTTP 200 with null `content` and garbled `reasoning` text. The results file reports these 24 rows as their own kind.
- **Plan figures corrected against the code and rows.** The notebook has five rules, not four. "At least 10 cases" is counted among cases the airline did not cancel. The Wilson width at 300 cases is 6.8, not 5. The median seconds per 49-rule case is 44.3, not 44.4.
- **Weak tests found by mutation runs.** Several tests passed with the code they guard deleted (for example the hosted-rows-beyond-the-cases-run test). Each was rewritten until the mutation failed it.
- **Interpreter.** The default `python3` has no `z3`, so one test file errors under it. The repository's `.venv/bin/python` has pytest and z3, and the suite passes under it.

## Verification

Run on 2026-11-11 after the last task commit (load 7.6, swap 1.4 of 3 GB):

- `.venv/bin/python -m pytest -q`, the whole suite: **1,592 passed in 90.4 s**, exit 0.
- `python policy_llm_summary.py --check`, `policy_llm_projection.py --check`, `policy_llm_cases.py --check` and `policy_llm_long.py --check`: all exit 0. The last two report that the committed files match a rebuild.
- Counts from the raw files, read by a separate script that imports none of the project code: `policy_llm_results.jsonl` has 578 lines: 300 Qwen rows (ids 0 to 149 once for each model, and these are the first 300 lines) and 278 hosted rows with `provider: openrouter`. n per hosted model is 33, 32 and 15, as in the plan. `long_policy_results.jsonl` has ids 0 to 99 once each, 26 of them correct. `cases.jsonl` has 300 lines and `long_cases.jsonl` has 100.
- The passage is in `DETAILED-OUTLINE.md` once. The test that checks it against the results file passes.
- `07_policy_check.ipynb`, `qwen_generate.py` and `ncm_faithfulness_summary.py` have no diff between the commit before the plan was added and HEAD.
- The OpenRouter key's value was searched for in all 337 tracked files plus `docs/*.log` and `docs/*.out`, without printing it: found in none.
- All 57 commit hashes cited in the plan's new `Commits:` lines resolve.

What this does not show: the results hold for two Qwen models, one prompt, greedy decoding, thinking off, a 32-token limit, and one 49-rule policy. The hosted arm saw a different token budget (1,024 or 2,048, with hidden reasoning) and only 33 cases, so it is not the same test as the Qwen arm. The AI reading of wrong replies is one pass with no human check.

## Issue ledger

The repo keeps none. No `ISSUES.md`, `TODO.md`, `ROADMAP.md`, `CHANGELOG`, `docs/*issue*.md` or other tracker file is tracked, and the plan names no remote issue (GitHub or Jira). `docs/queue.txt` lists the plan order and holds no status. The plan file is the only status record. Its 11 tasks were already `[x]` with their results written in; this step added a `Commits:` line to each, the same way `docs/openrouter_baseline_plan.md` records them.

Entries closed: none, because there are none. Entries left open: none.

Open decisions inside the plan, not ledger entries and left as they were:

- Whether hosted models belong in the book. It waits for the full 150 cases of task 3.2.
- Whether to run ConstraintBench: decided no on 2026-11-11, to be revisited only if the authors release the tasks and verifiers.

## Why execution stopped

Complete: every task in the plan is `[x]`, the committed results match a fresh recomputation, and the verification above passes.

Uncommitted at the end of this step: the 11 `Commits:` lines in `docs/policy_llm_plan.md`, this summary, and lines the chain appended to `docs/policy_chain2.err` after the last commit. The outline edit is in a folder that is not a git repository and has no commit.
