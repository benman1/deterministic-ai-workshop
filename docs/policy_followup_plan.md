# Why small Qwen models answer "full", and whether reasoning first changes it

Follows `docs/policy_llm_plan.md` (finished 12 November 2026, results in `data/results/RESULTS_policy_llm.md`). That study found Qwen3-0.6B and Qwen3-1.7B right on 114 and 116 of 150 refund cases, the same as a rule that always answers `full` (114), with 0 and 2 right on the 36 cases that need `partial` or `deny`. It left two questions open: whether asking the model to name the rule before answering changes this, and whether the `full` habit is a fixed preference of the model or follows from the prompt.

## Expected benefits
1. A measured answer to "does reasoning first fix it": accuracy of both Qwen models on the same 150 cases with a reason-first prompt, with Wilson intervals and a paired test against the one-word prompt.
   Signal: `RESULTS_policy_llm.md` has a section "Reason first" with n, right, Wilson 95% and the McNemar result for both models.
2. A measured answer to "is `full` a prior of the model or an effect of the prompt": the probability the model gives the word `full` as its first token, on the 36 cases that need something else, under the original outcome order and a reversed order.
   Signal: the same file has a table of mean first-token probabilities and the share of cases where `full` is the top token under each order.
3. The book's policy section can say whether the failure is "small models cannot apply the rules" or "small models answer before they read the rules". **Speculative**: it depends on what benefits 1 and 2 show.
   Signal: the outline paragraph for the solver section names the reason-first result with its numbers.

## Critical path
1. 1.1 reason-first prompt and reading rule, fixed before any run. Unblocks 2.1.
2. 2.1 run Qwen3-1.7B on 20 cases, read the replies. Unblocks 2.2.
3. 2.2 the rest of both models. Unblocks 3.1.
4. 3.1 summary and outline paragraph.

### Float
- 1.2 first-token probabilities (independent of the reason-first runs; a forward pass per case).
- 2.3 reason-first on the 49-rule policy, 40 cases, Qwen3-1.7B only.

Start first: 1.1 and 1.2 can start together.

## Constraints
- In scope: the five-rule policy and the 150 cases of `policy_llm_plan.md` (ids 0 to 149 of `cases.jsonl`), Qwen3-0.6B and Qwen3-1.7B on CPU, thinking off, greedy decoding, new files only.
- Out of scope: other prompts than the two named here; models other than the two Qwen models; the hosted models (a separate process, `policy_llm_hosted.py`, is appending to `policy_llm_results.jsonl` while this plan runs).
- Never do: edit, add to or commit `data/results/26_policy_llm/policy_llm_results.jsonl`, `policy_llm_hosted_*` or `RESULTS_policy_llm.md` blocks that are generated from them while that process runs (check that `pgrep -f '[p]olicy_llm_hosted.py'` prints nothing before touching them: plain `pgrep policy_llm_hosted` matches the process name `python` and always prints nothing; the section for this plan goes in a new file `data/results/RESULTS_policy_reason.md` and is linked from `RESULTS_policy_llm.md` only after the hosted process has ended); print or store any key; change `prompt.txt` or `cases.jsonl`; choose the prompt after seeing results.
- Python: model runs use `~/ncm-study/.venv/bin/python` (torch 2.2.2, transformers 4.55), as `policy_llm_run.py` does. Tests use `.venv/bin/python -m pytest -q`.
- Machine load: the Mac was at load 31 and swap 82% when this was written. Print `uptime` and `sysctl vm.swapusage` before each model run. Do not start a model run above 90% swap.

## What was seen before this plan (disclosure)
A probe on 5 cases of Qwen3-1.7B (ids 6, 9, 10 and two more) ran three prompts. Original prompt: first-token probability of `full` between 0.92 and 0.99 on the non-`full` cases, reply starts `full`. Outcomes listed in reverse order: `full` first-token probability 1.0 on those cases. Reason-first prompt (160 new tokens): named R4 and answered `partial`, named R5 and answered `deny`, on the three cases whose replies were read. The reason-first prompt below was written after that probe, so the probe cases are in the 150 and the result is not a blind test of the wording. The decision rules below were written before the 150-case run.

## Pre-registered hypotheses and decision rules
- P4: Qwen3-1.7B with the reason-first prompt is right on more of the 36 cases that need `partial` or `deny` than with the one-word prompt (2 of 36). One-sided exact McNemar on the 36 paired cases, alpha 0.05.
- P5: the same for Qwen3-0.6B (0 of 36 with the one-word prompt).
- P6: Qwen3-1.7B with the reason-first prompt is right on more than 76.0% of all 150 cases, the rate of an always-`full` rule. Supported if the lower end of the Wilson 95% interval is above 76.0%.
- Descriptive, no test: first-token probability of `full` on the 36 cases, two orders.
- Reading of a reply (fixed now): the outcome is the word after the last `Answer:` in the reply, lowercased, markdown asterisks ignored. No such line, or no outcome word after it, is an error of kind "no outcome". The first-word reading of `policy_llm_run.parse_outcome` is stored beside it as `first_word` and is not used for the primary result, because the reasoning text names outcomes (for example "full" inside a rule).
- Reason-first prompt (saved as `reason_prompt.txt`): the text of `prompt.txt` with its last line replaced by `First name the rule that applies and check its condition against the case. Then write the final line as: Answer: full, partial or deny.` Thinking off. At most 256 new tokens.

## Threats to validity
- Internal: the prompt differs from the original in two ways (a reasoning instruction and a longer budget), so a gain cannot be assigned to one of them.
- Construct: "right on the final line" is not "reasoned correctly"; a reply can name the wrong rule and still land on the right word. 2.1 reads 20 replies by hand and says what it saw.
- Statistical: 36 non-`full` cases give a Wilson interval about 15 points wide; the tests are paired on the same cases.
- External: two models, one policy, one wording. The 49-rule float (2.3) is 40 cases and one model and is not pooled with the five-rule rows.
- The probe cases are in the data (see disclosure).

## The shape of it
```mermaid
flowchart TD
    A["case sentence + five rules"] --> B["one-word prompt (done: answers full)"]
    A --> C["NEW: reason-first prompt"]
    A --> D["NEW: first-token probabilities, two outcome orders"]
    C --> E{"Answer line equals plain function?"}
    E -- "yes" --> F["correct"]
    E -- "no" --> G["wrong outcome"]
    E -- "no Answer line" --> H["no-outcome error"]
```
The reason-first arm shows whether reading the rules before answering helps. The first-token arm shows whether `full` is a property of the model or of how the prompt lists outcomes.

## Phase 1: prompt, reader and probabilities
Serves: benefits 1, 2
- [x] 1.1 `policy_llm_reason.py`: runs the reason-first prompt like `policy_llm_run.py` (same hash precondition on `cases.jsonl` and `prompt.txt`, per-case line printed and flushed, `--resume`, rows in `data/results/26_policy_llm/policy_reason_results.jsonl`), with `reason_prompt.txt` and a pure `parse_answer_line(reply)` implementing the reading rule above. Fields: those of `policy_llm_run.py` plus `first_word`. Tests in `test_policy_llm_reason.py` run under the workshop interpreter with a fake model.
  Acceptance: `.venv/bin/python -m pytest -q test_policy_llm_reason.py` passes; tests cover a reply with `Answer: **deny**`, a reply that names `full` in its reasoning and answers `partial`, a reply with no Answer line, and a resumed run that refuses a changed prompt.
  Files: `policy_llm_reason.py`, `test_policy_llm_reason.py`, `data/results/26_policy_llm/reason_prompt.txt`
  Done 2026-11-12 (written, not yet committed): `reason_prompt.txt` is `prompt.txt` with its last line replaced by the plan's sentence (`diff` shows that one line and nothing else). `policy_llm_reason.py` reuses `read_cases`, `select_cases`, `read_done`, `fill_prompt` and `parse_outcome` from `policy_llm_run.py` (not edited) and adds `parse_answer_line`, `reason_template`, `read_reason_inputs`, `run_cases`, `report` and `load_for_reason` (the loader of `load_for_policy` with 256 new tokens; it is repeated because that module's limit is a constant of 32). Rows hold the fields of the one-word run plus `first_word`; `prompt_sha256` is the hash of the filled reason prompt. Before a model loads, the script checks `cases.jsonl` and `prompt.txt` against `cases.meta.json` and that `reason_prompt.txt` is exactly `reason_template(prompt.txt)`; `--resume` refuses rows made with another prompt, including the one-word rows. `--reason-prompt` is a new option so task 2.3 can point at a long-policy reason prompt. Machine load and swap are printed before each model loads and after each run. 62 tests in `test_policy_llm_reason.py` pass. Two deliberate breakages each failed the matching tests (primary reading changed to the first outcome word: 2 failures; `main` given the one-word template: 1). Whole suite, after wiggum's verify step failed once: 1655 passed, 1 skipped, exit 0 (222 s, load 33, swap 48%). The one failure was `test_policy_llm_summary.py::test_the_committed_results_file_is_current`, not caused by this task (it failed the same way with my files moved out). The cause: `policy_llm_hosted.py` was still running (my first note here said it had ended; that was wrong, because `pgrep policy_llm_hosted` matches the process name `python`, not the script, so it found nothing; use `pgrep -f '[p]olicy_llm_hosted.py'`, which prints pids only). It appends to `policy_llm_results.jsonl` and rewrites `policy_llm_hosted_models.json` only in its `finally` block when the run ends, so mid-run the status file is behind the rows (50, then 61, then 65 rows against the file's 33) and the check was right to say so. Fix, in `test_policy_llm_summary.py` only: that test skips, with the reason printed, while another process holds the exclusive `flock` the hosted script takes on the results file for its whole run, and checks as before when no one holds it; two new tests cover the lock helper (a held lock is seen, a released one is not, and the file is not changed). With the lock treated as free the original assertion still fails with the same message, so the guard hides nothing once the run has ended. **The check is skipped, not passed, until the hosted run ends; run it once then (`.venv/bin/python -m pytest -q test_policy_llm_summary.py`), and expect it to need the status file the run writes at its end.** No hosted file, `policy_llm_results.jsonl` or the process was touched. Spot checks on the real `cases.jsonl`, `prompt.txt` and `reason_prompt.txt` with a fake model, input -> expected -> actual: (1) happy, qwen3-1.7b on ids 6 to 10 with replies ending `Answer: partial`, `full`, `**full**`, `**deny**`, `deny` -> exit 0, 5 rows, 5 log lines, parsed equal to plain on all 5 -> exactly that; (2) edge, a reply cut at the limit with no Answer line, an empty reply, and a reply that names `full` in its reasoning and answers `partial` -> 3 rows kept, parsed `[None, None, 'partial']`, `no outcome: 2` in the report, `first_word` `full` on the third -> exactly that (my expectation that the cut reply's `first_word` would be `partial` was wrong: it says `half`, which is not an outcome word, so `None` is right); (3) failure, `prompt.txt` with a line added, `reason_prompt.txt` reworded, `--resume` over 3 rows of the one-word run copied from `policy_llm_results.jsonl`, an existing output without `--resume`, and `--start 299 --n 5` -> each exit 1 with a one-line error and no model loaded (`SHA-256 mismatch`; `is not prompt.txt with its last line replaced`; `different prompt`; `already exists`; `cannot reach 304`), the resumed file unchanged -> exactly that. No real model was loaded: that is task 2.1. `--help` and the import work under `~/ncm-study/.venv/bin/python`. Machine at the time of the tests: load 24 to 75, swap 2.1 to 2.4 GB of 3 GB (71 to 79%).
- [ ] 1.2 `policy_llm_firsttoken.py`: for each of the 150 cases and each Qwen model, one forward pass per prompt (original order, outcomes reversed in both the legend and the final instruction), storing the probability of the first token of `full`, `partial` and `deny` and the top token. Rows in `policy_firsttoken_results.jsonl`, one line printed per case. Run under `~/ncm-study/.venv/bin/python`.
  Acceptance: the file holds 150 rows per model per order (600); every row's three probabilities lie in [0, 1]; the 5-case check against the probe numbers above (0.92 to 1.0 on the non-`full` cases, original order, Qwen3-1.7B) holds or the difference is explained in the file.
  Files: `policy_llm_firsttoken.py`, `test_policy_llm_firsttoken.py`, `data/results/26_policy_llm/policy_firsttoken_results.jsonl`

### Acceptance Criteria
**Happy Path** — Given the saved cases and prompt, When both scripts run, Then each writes its rows and prints a line per case.
**Edge Cases** — a reply cut before the Answer line is a "no outcome" error and is counted, not dropped.
**Error States** — a changed `prompt.txt` or `cases.jsonl` stops the script before a model loads.
**Non-Functional** — `uptime` and swap printed before each run; `--help` text names the output file.

## Phase 2: the runs
Serves: benefit 1
- [ ] 2.1 Run Qwen3-1.7B reason-first on ids 0 to 19 as a tracked background task, read the log after the first case and after the last, then read all 20 replies. Write `data/results/26_policy_llm/policy_reason_probe.log` with seconds per case, the median, and what the replies show (rule named correctly or not, Answer line present or not).
  Acceptance: 20 rows in `policy_reason_results.jsonl`; the log file states median seconds per case and the count of replies without an Answer line. Stop rule: if median seconds per case is above 120, or more than 5 of 20 replies lack an Answer line, stop and write the reason in the log instead of running 2.2; the plan then records the smaller n.
  Files: `data/results/26_policy_llm/policy_reason_results.jsonl`, `data/results/26_policy_llm/policy_reason_probe.log`
- [ ] 2.2 Run ids 20 to 149 for Qwen3-1.7B, then ids 0 to 149 for Qwen3-0.6B, with `--resume`, as a tracked background task; read the log after the first 5 cases of each model.
  Acceptance: 150 rows per model in `policy_reason_results.jsonl`, each checked against `cases.jsonl` (`plain` equals the case's `plain`); exit code 0.
  Files: `data/results/26_policy_llm/policy_reason_results.jsonl`
- [ ] 2.3 (float) Reason-first on ids 0 to 39 of `long_cases.jsonl` with `long_prompt.txt` adapted the same way, Qwen3-1.7B only.
  Acceptance: 40 rows in `policy_reason_long_results.jsonl`, or a log line saying the stop rule of 2.1 applied (median above 150 s per case).
  Files: `policy_llm_reason.py`, `data/results/26_policy_llm/policy_reason_long_results.jsonl`

## Phase 3: summary
Serves: benefits 1, 2, 3
- [ ] 3.1 `policy_reason_summary.py` writes `data/results/RESULTS_policy_reason.md` (generated blocks between markers, hand-written notes outside): accuracy per model with Wilson 95%, right on the 36 non-`full` cases with Wilson, the paired exact McNemar tests of P4 and P5, the Wilson test of P6, first-token table for both orders, the error count by kind, and 5 replies per model read by hand. A `--check` flag recomputes the blocks.
  Acceptance: `.venv/bin/python policy_reason_summary.py --check` exits 0; each figure in the file recomputes from the two results files; the file states which hypotheses were supported and which were not, including if none.
  Files: `policy_reason_summary.py`, `test_policy_reason_summary.py`, `data/results/RESULTS_policy_reason.md`
- [ ] 3.2 Add to `/Users/ben/Dropbox/projects/deterministic_ai/DETAILED-OUTLINE.md`, at the end of the Qwen paragraph of "4.3 Checking the rules with a solver", two or three sentences with the reason-first and first-token results, numbers and caveats as in the summary file. Do not change other sentences. Extend `test_policy_llm_outline.py` so that every number in the new sentences is found in `RESULTS_policy_reason.md`.
  Acceptance: the extended test passes; the sentences state n, the interval, that the prompt was written after a 5-case probe, and which of P4, P5 and P6 held.
  Files: `/Users/ben/Dropbox/projects/deterministic_ai/DETAILED-OUTLINE.md`, `test_policy_llm_outline.py`

### Acceptance Criteria
**Happy Path** — Given both results files complete, When the summary runs, Then the file holds every figure the outline sentences quote.
**Error States** — a missing row makes `--check` exit non-zero and name the model and case id.
**Non-Functional** — `.venv/bin/python -m pytest -q` passes for the whole repo.

## Sequencing — what can ship independently
- 1.2 ships alone: it reads cases and runs forward passes, and changes no other file.
- 1.1 then 2.1 then 2.2: 2.2 waits for the stop rule check in 2.1.
- 2.3 ships alone after 2.1.
- 3.1 waits for 2.2; 3.2 waits for 3.1.
