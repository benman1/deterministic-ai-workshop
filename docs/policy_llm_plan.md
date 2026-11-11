# Small language models against a refund policy with solver ground truth

Follows `docs/ncm_faithfulness_plan.md`. That study asked whether a model's free text stays supported by its source. This one asks a constraint question with an exact answer: given a written refund policy and a case, does a small model return the outcome the policy requires? Notebook 07 (`07_policy_check.ipynb`) holds the policy, a Z3 solver and a plain function that agree on 5,000 random cases, so ground truth costs nothing and no scorer needs validating.

## Expected benefits
1. A measured answer, with intervals, to "can a small language model apply a written policy", on the same policy the book's solver checks.
   Signal: `data/results/RESULTS_policy_llm.md` holds accuracy per model with a Wilson 95% interval and n, and a paired McNemar test between models.
2. A count of errors by kind (wrong outcome on a boundary day, wrong outcome far from a boundary, answer that is not one of the three outcomes), so the book can say where models fail and not only how often.
   Signal: the same file has an error table with counts per model.
3. A second case for the book's claim that code owns the decision: if models miss cases a 4-line function gets right, the solver check in chapter 5 has a measured reason to exist. **Speculative**: it holds only if the models do miss cases.
   Signal: the results file states the plain function's accuracy (100% by construction on these cases) next to each model's.

## Critical path
1. 1.1 case set and prompt, fixed before any model runs, unblocks every run.
2. 2.1 probe on 20 cases, read by hand, unblocks scaling.
3. 3.1 full local runs, unblocks the analysis.
4. 4.1 analysis and results file.

### Float
- 3.2 hosted larger models through OpenRouter (rate limit 20 requests per minute; see `docs/openrouter_baseline_plan.md` for the client and the daily limit). The study stands without it.
- 3.3 the 49-rule long policy variant.

Start first: 1.1.

## Constraints
- In scope: the 3-fact refund policy of notebook 07 (`days`, `flex`, `airline`; outcomes `full`, `partial`, `deny`), Qwen3-0.6B and Qwen3-1.7B on CPU with thinking off, greedy decoding, new files only.
- Out of scope: NCM. Its released checkpoints are trained for XSum, WMT14, Sudoku, LM1B, TinyStories and OpenWebText; none takes a policy and a case, and training one would be a different study. The Sudoku checkpoint is the nearest constraint task and is not a policy task.
- Never do: print or store the OpenRouter key; edit notebook 07 or its results; choose the prompt after seeing results.
- ConstraintBench (arXiv 2602.22465) is not run here. Its abstract reports 65.0% feasibility (not "constraint satisfaction") for the best model on 200 optimisation tasks. Task 1.2 found no release of its tasks or verifiers (the abstract says they "will be" released and the paper links none), so it cannot be run; `data/results/26_policy_llm/constraintbench_note.md` has the evidence.

## Pre-registered hypotheses and decision rules
Written before any model output exists.
- P1: Qwen3-1.7B agrees with the plain function on fewer than 95% of cases. Supported if the upper end of the Wilson 95% interval is below 95%.
- P2: Qwen3-1.7B has higher accuracy than Qwen3-0.6B. Exact McNemar, two-sided, alpha 0.05.
- P3: errors cluster at the day thresholds (days 1 and 2, 13 and 14): the error rate on cases within one day of a threshold exceeds the rate elsewhere. Fisher exact, two-sided, alpha 0.05.
- Primary outcome: share of cases where the model's outcome equals the plain function's. A reply counts when the first of the words full, partial or deny in it (lowercased) is the outcome; no such word is an error of kind "no outcome".
- Cases: 300, drawn with the notebook's generator (`random.seed(m.SEED)`, days 0 to 60, flex 30%, airline 15%) and then topped up so that each of the 8 threshold-adjacent day values (1, 2, 13, 14 with flex both ways) has at least 10 cases in which the airline did not cancel (an airline cancellation is `full` on any day), since random draws hit them rarely. The first 231 generator draws are kept and 69 top-ups fill the rest of the 300; rows are then shuffled with the seed. Fixed in `data/results/26_policy_llm/cases.jsonl` before running.
- Prompt: the five rules (R1 to R5; the notebook's `POLICY` has five, not four) as the notebook's rule names give them, a one-line legend of the three outcome words (the rule names say "half" and "none"; the outcome words are `partial` and `deny`), then the case in one sentence, then "Answer with one word: full, partial or deny." One prompt, fixed in 1.1 before any model ran.

## Threats to validity
- Internal: a prompt that words the rules differently from the notebook changes the task. Mitigation: the rules are rendered from the same POLICY list, and the rendered text is saved.
- Construct: three facts and three outcomes is a small policy; accuracy here does not carry to 49 rules. 3.3 tests one longer policy and says so.
- Statistical: 300 cases give an interval about 5 points wide near 90%; differences under that are not claimed.
- External: two Qwen models, one prompt, greedy decoding. A different prompt may move results; the report says "this prompt".
- Reproducibility: model revisions, prompt text, case file hash and seed are recorded in the results file.

## The shape of it
```mermaid
flowchart TD
    A["case: days, fare type, who cancelled"] --> B["plain function (ground truth)"]
    A --> C["NEW: small model reads the policy text and the case"]
    C --> D{"outcome equals ground truth?"}
    D -- "yes" --> E["correct"]
    D -- "no" --> F["error, sorted by kind"]
    D -- "no outcome word" --> G["no-outcome error"]
```
The test needs no scorer: the answer is one of three words and the function says which. The new part is the model arm and the error table.

## Phase 1: cases and prompt
Serves: benefits 1, 2
- [x] 1.1 Write `policy_llm_cases.py` that builds the 300 cases and the prompt from notebook 07's rule list, writes `data/results/26_policy_llm/cases.jsonl` (with the plain function's outcome per case) and `prompt.txt`.
  Acceptance: file has 300 rows; the plain outcome equals the Z3 `check` outcome on all 300; each threshold-adjacent day has at least 10 cases; `test_policy_llm_cases.py` passes.
  Files: `policy_llm_cases.py`, `test_policy_llm_cases.py`, `data/results/26_policy_llm/`
  Done 2026-11-11: `data/results/26_policy_llm/cases.jsonl` has 300 rows (231 generator, 69 top-up), `prompt.txt` and `cases.meta.json` (seed, counts, SHA-256 of cases, prompt and notebook, z3 4.12.2). 27 tests pass in `test_policy_llm_cases.py`; the whole suite passed: 1,270 tests, 252 s, at load 50 and swap 54% (so slow, not failing). The script reads notebook 07's code cells (the `POLICY` cell, `def check`, `def plain`) and runs them, so the rules are not copied; the notebook is unchanged (`git status` empty for it). Z3's `check` allows exactly the plain outcome and refuses the other two on all 300 cases (stronger than the acceptance, which asked only for the plain outcome). Every threshold value has exactly 10 cases with no airline cancellation: days 1, 2, 13, 14, each with flex true and false. Plain outcomes: full 234, partial 44, deny 22. Spot checks, input -> expected -> actual: (1) happy, `policy_llm_cases.py --check` on the written files -> exit 0, "match a rebuild" -> exactly that; (2) edge, `--n 80` (the smallest set that can hold 8 x 10) -> 80 rows, 10 per value, 0 generator rows -> exactly that, and `--n 79` -> exit 1 `error: 79 cases cannot hold 10 for each of 8 threshold values (80 needed)`, nothing written -> exactly that; (3) failure, a copy of the notebook with the `POLICY` cell removed -> exit 1 and a one-line error, no traceback, no output folder -> `error: broken.ipynb: expected one code cell containing 'POLICY = [', found 0`, exit 1, folder not created. Corrections made against the code: (a) the notebook's policy has five rules, not four (line 38 above); (b) "at least 10 cases" is counted among cases the airline did not cancel, since those cases cannot test a threshold (line 37 above); (c) the project `.venv` had no `z3`, so it was installed with `uv pip install --python .venv/bin/python z3-solver==4.12.2.0` (pinned in `requirements.txt`; `setuptools<81`, also pinned there, supplies the `pkg_resources` that z3 4.12 imports). The prompt adds a legend line, decided before any model ran. Note for 4.1: `full` is 234 of 300 (78%), so a model that always says `full` scores 78%; report that baseline beside each model so the 95% line of P1 is read against it.
- [x] 1.2 Check whether ConstraintBench data and verifiers are public (arXiv 2602.22465; the paper links no repository, so GitHub, Hugging Face and the authors' site were searched) and write three lines in `data/results/26_policy_llm/constraintbench_note.md`: released or not, size, what a run would need.
  Acceptance: the note names a URL that was opened, or says no release was found and lists where it looked.
  Files: `data/results/26_policy_llm/constraintbench_note.md`
  Done 2026-11-11: `data/results/26_policy_llm/constraintbench_note.md` says no release was found and names 21 URLs, each requested on 2026-11-11 (the paper, the three ConstraintBench repositories, the authors' site and the Hugging Face and GitHub searches were read; the Gurobi and Anthropic links are the paper's own outside links, checked for status only). Findings: the abstract of v2 (27 Feb 2026) says "ConstraintBench and all evaluation infrastructure will be publicly released"; the full text (HTML and PDF) has no GitHub or Hugging Face link; Hugging Face has no dataset, model or Space for it and no page for the paper (404); the authors' account `Haladir` on GitHub has 0 public repositories; the three GitHub repositories named ConstraintBench are not the paper's (two are unrelated benchmarks, one is an independent rebuild of 4 of the 10 domains with no results yet, which itself says the original was not public in October 2026). Size from the paper: 200 tasks, 20 in each of 10 domains, six frontier models, Gurobi-proven optima. A run would need the tasks and verifiers rebuilt from the paper (a separate plan) and a Gurobi licence, and does not suit the two Qwen models at this scale. Spot checks, input -> expected -> actual: (1) happy, re-open every URL in the note -> 20 return 200 and the Hugging Face paper page returns 404 as the note says -> 21 URLs, all as stated, exit 0; (2) edge, the empty Hugging Face search needs a control -> the same query shape for `squad` returns hits and for the arXiv id of "Attention Is All You Need" returns 100 models, 9 datasets, 100 Spaces, while ConstraintBench returns 0, 0, 0 -> exactly that; a GitHub repository search for a known repository returns a hit -> true; (3) failure, a copy of the note with an invented GitHub URL -> exit 1 "1 URL(s) did not return the status the note implies" -> exactly that, and a copy with the first line renamed -> exit 1 "line should start with 'Released:'" -> exactly that. Corrections made against the source: (a) the abstract reports 65.0% feasibility, not "constraint satisfaction" (Constraints section above); (b) the paper has no linked repository (this task's wording above). No code changed, so no new test file and no suite run; the checker was a throwaway script outside the repository. Effect on the open decision below: ConstraintBench itself cannot be run, so the decision resolves to not run.

## Phase 2: probe
Serves: benefits 1, 2
- [x] 2.1 Write `policy_llm_run.py` (one line printed per case, flushed: index, model, reply, parsed outcome, correct, seconds) and run it on the first 20 cases for both Qwen models.
  Acceptance: `policy_llm_results.jsonl` has 40 rows; the log shows seconds per case; the replies are read and any parsing problem is fixed before 3.1 (the prompt is not changed, only the parser).
  Files: `policy_llm_run.py`, `test_policy_llm_run.py`, `data/results/26_policy_llm/`
  Done 2026-11-11: `data/results/26_policy_llm/policy_llm_results.jsonl` has 40 rows (cases 0 to 19 once per model, exit 0) and `policy_llm_probe.log` has one flushed line per case with the reply, parsed outcome, plain outcome, tokens, seconds and a running count. Run: `~/ncm-study/.venv/bin/python policy_llm_run.py --n 20`. The script reads `cases.jsonl` and `prompt.txt`, refuses to start unless both match the SHA-256 values in `cases.meta.json`, and with `--resume` refuses rows made with another prompt (hash of the filled prompt per row), so the prompt cannot change after results exist. Decoding is greedy, thinking off, float32, at most 32 new tokens (chosen before any output; the plan did not name a limit). 69 tests in `test_policy_llm_run.py` pass; the whole suite passed: 1,339 tests, 463 s, at load 264 and swap 71% (slow, not failing). Three deliberate breakages in a temp copy each failed the matching tests (regex without word boundaries: 4 failures; hash check removed: 3; stale-prompt guard removed: 1).
  What the replies show (all 40 read; every stored `parsed` re-derives from its `reply`, 40 of 40): both models answered `full` on all 20 cases. 37 replies are the single word `full`; 3 (Qwen3-1.7B, cases 6, 9, 10) are `full` followed by an explanation cut at 32 tokens, for example "full The customer cancelled a standard fare booking 1 day before departure, which falls under **R5** (under 2 days out), and the rule". Each reply starts with its outcome word, so the first-word rule reads the answer the model committed to; no reply lacked an outcome word. No parsing problem was found and the parser is unchanged (the plan's rule: the first of full, partial, deny, as whole words, lowercased). Each model is right on 15 of 20, the 15 cases whose plain outcome is `full`, and wrong on the 5 that are not (cases 6 and 15 `partial`; 9, 10 and 14 `deny`): the accuracy of an always-`full` answer, 75% on these 20 and 78% on all 300. This is 20 cases, not a result; it says only that the full run must be read against that baseline (task 4.1b below). If it held over 300 cases, P2 would have no discordant pairs.
  The pipeline is not the cause: the chat-template text for case 9 holds the five rules, the legend, the case, the instruction and the empty think block (142 tokens), and the 1.7B's explanations cite the case's days and rule R5, so it read the case.
  Timing (the log shows seconds per case): Qwen3-0.6B median 23.3 s (range 19.9 to 30.1); Qwen3-1.7B median 27.7 s (range 8.3 to 157.0; the 17 one-word replies median 14.9 s, the 3 cut replies 88 to 132 s, the first case 157 s while the weights loaded). The machine, not the model, sets the speed: load average read 47 to 495 and swap 66% to 89% during the run, and the same 1.7B case 6 took 115.9 s in the probe and 247.8 s when repeated. For 2.2: project from time per case under the load of that moment, and count that a reply that runs to 32 tokens costs several times a one-word reply.
  Corrections made against the code: (a) the first design added two keyword parameters to `load_qwen` in `qwen_generate.py`; the full suite then failed `test_ncm_faithfulness_summary.py::test_committed_results_name_the_commit_of_every_script_and_it_holds_that_version`, because the committed NCM results pin `qwen_generate.py` to commit `a881e76ef4` byte for byte. The edit was reverted (`git diff` of that file is empty) and `policy_llm_run.py` carries its own loader (`load_for_policy`), importing only `SYSTEMS`, `Generation`, `Model`, `clean_summary` and `quiet_tokenizers` from it. (b) Because the loader changed after the probe, cases 6 (both models) and 9 (0.6B) were run again through the final code into a scratch file: reply, parsed outcome, token count, cut flag and prompt hash match the stored rows on all three, including the 32-token reply. (c) A background monitor on the log with `cut` in the pipe stayed silent for ten minutes (the pipe buffers); the runs were read from the log file instead.
  Spot checks, input -> expected -> actual: (1) happy, `--n 20` on both models -> 40 rows, a seconds value on every case line, exit 0 -> 40 rows, 40 case lines with seconds, exit 0; ids 0 to 19 once per model, plain outcome and prompt hash equal those recomputed from `cases.jsonl` and `prompt.txt` -> exactly that; (2) edge, `--n 20 --resume` on the finished file -> "nothing to do", exit 0, file unchanged -> exactly that (same SHA-256 before and after, exit 0); a range past the end, `--start 299 --n 2` -> exit 1 `error: the cases file has 300 cases, so --end/--n cannot reach 301`, no output file -> exactly that; `--start 300` -> exit 1 `error: the range 300..300 is empty` -> exactly that; (3) failure, a copy of `prompt.txt` with "one word" changed to "two words" -> exit 1, no model loaded, no output file -> `error: prompt.txt differs from the file cases.meta.json describes (SHA-256 mismatch) ...`, exit 1; `--end 5 --n 2` -> exit 1 `error: give --end or --n, not both`; `--resume` on a file with a damaged line -> exit 1 `... line 1 is not a result record of a known system` -> exactly that. For 3.1: run `~/ncm-study/.venv/bin/python policy_llm_run.py --start 20 --resume`; it skips the 40 rows above and appends the rest.
- [ ] 2.2 Stop rule: if the projected time for 300 cases on both models exceeds 60 minutes, reduce to 150 cases and record why.
  Acceptance: the decision and the projection are written in the results file draft.
  Files: `data/results/RESULTS_policy_llm.md`

## Phase 3: scale
Serves: benefits 1, 2
- [ ] 3.1 Run the remaining cases for both Qwen models (`~/ncm-study/.venv/bin/python policy_llm_run.py --start 20 --resume`, after 2.2 has set the case count).
  Acceptance: `policy_llm_results.jsonl` has one row per case per model; no case is missing.
  Files: `data/results/26_policy_llm/policy_llm_results.jsonl`
- [ ] 3.2 (float) Run the same cases on the hosted models in `docs/openrouter_baseline_plan.md`, within that client's daily limit; skip if the key or the limit blocks it and say so.
  Acceptance: rows for each model that ran, with n per model; a skipped model is listed with the reason.
  Files: `data/results/26_policy_llm/policy_llm_results.jsonl`
- [ ] 3.3 (float) Run 100 cases of the 49-rule policy from notebook 07 (rules rendered as text; ground truth by the notebook's priority order) on Qwen3-1.7B.
  Acceptance: a row per case with correct or not; the report states that it is one longer policy.
  Files: `data/results/26_policy_llm/long_policy_results.jsonl`

## Phase 4: analysis
Serves: benefits 1, 2, 3
- [ ] 4.1 Write `policy_llm_summary.py` that computes accuracy with Wilson intervals, the McNemar test between the two Qwen models, the threshold-adjacent against other error rates with Fisher exact, and the error table; write `data/results/RESULTS_policy_llm.md` with a decision line for P1, P2, P3 using the rules above.
  Acceptance: every number in the results file is recomputed by `python policy_llm_summary.py --check`; `test_policy_llm_summary.py` passes; a hypothesis that fails is stated as failed.
  Files: `policy_llm_summary.py`, `test_policy_llm_summary.py`, `data/results/RESULTS_policy_llm.md`
- [ ] 4.1b (added 2026-11-11 after the 20-case probe, so not pre-registered) Report the "always full" baseline next to every model: the probe showed both Qwen models answered "full" on 40 of 40 replies, so their accuracy (15 of 20 each) equals the share of full cases. Add the share of replies per outcome word for each model, and the accuracy on cases whose required outcome is not full.
  Acceptance: the results file lists the always-full accuracy on all cases and the models' accuracy on the non-full cases with a Wilson interval; the decision line for P1 to P3 is read against that baseline and says so.
  Files: `policy_llm_summary.py`, `data/results/RESULTS_policy_llm.md`
- [ ] 4.2 Read 20 wrong replies per model (all if fewer) and add examples, labeled as read by an AI, to the results file.
  Acceptance: the file has the examples and says how many were read of how many wrong.
  Files: `data/results/RESULTS_policy_llm.md`
- [ ] 4.3 Add a short result paragraph to the policy chapter's section 4.3 (checking the rules with a solver, companion notebook 07) in `/Users/ben/Dropbox/projects/deterministic_ai/DETAILED-OUTLINE.md`, tagged `[A: our run]`, with the limits stated.
  Acceptance: the paragraph's figures match the results file; no claim goes beyond the Qwen models and this prompt.
  Files: `/Users/ben/Dropbox/projects/deterministic_ai/DETAILED-OUTLINE.md`

## Open decisions
- Whether to run ConstraintBench itself: decided no on 2026-11-11 (task 1.2: not released). Revisit if the authors publish the tasks and verifiers; it would then be a separate plan.
- Whether hosted models (3.2) belong in the book: they change the claim from "small models" to "models".

## How this reaches users
The result enters that section 4.3 and, if the models miss many cases, the argument for the solver check. Notebook 07 is not changed; a new notebook is a later decision once numbers exist.

## Sequencing — what can ship independently
- Phase 1 ships alone. Phase 2 must come before 3. 3.2 and 3.3 are float and ship independently. 4.1 needs 3.1. 4.3 waits for 4.1 and 4.2.
