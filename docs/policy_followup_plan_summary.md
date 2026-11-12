# Execution summary: why small Qwen models answer "full", and whether reasoning first changes it

Plan: `docs/policy_followup_plan.md`. Date: 2026-11-12. Execution stopped because: complete. All 7 tasks (1.1, 1.2, 2.1, 2.2, 2.3, 3.1, 3.2) are `[x]`; none is `[ ]` or `[~]`. Task 2.3 is `[x]` through the second form of its acceptance criterion (a log line saying the stop rule applied), so its file holds 5 of the 40 planned rows (see "What was deferred").

## What was implemented

| Task | Commits | Result |
|---|---|---|
| 1.1 Reason-first prompt and reader | `770eb10`, `a2ce969`, `784a48d`, `fd1736f` | `reason_prompt.txt` is `prompt.txt` with its last line replaced. `policy_llm_reason.py` runs it with the same hash precondition, a flushed line per case and `--resume`. `parse_answer_line` takes the word after the last `Answer:`. 62 tests with a fake model. `fd1736f` makes the committed-results check of `test_policy_llm_summary.py` skip while the hosted script holds its lock. |
| 1.2 First-token probabilities | `3d41bdf`, `e356367`, `3ec7489`, `8fb5334`, and the hosted-run commits `c9ef12b` to `dd815e2`, `39f616b`, `0f57e98` | `policy_llm_firsttoken.py` made 600 rows: 150 cases, 2 models, 2 outcome orders. Every probability is in [0, 1]. The 5-case probe check holds (0.9158 to 0.9929 original order, 0.9995 to 0.9998 reversed). 58 tests. |
| 2.1 Probe on 20 cases | `135da28`, `7909e12`, `7ccab33`, `06689cf` | Qwen3-1.7B on ids 0 to 19: median 41.22 s per case, 0 of 20 replies without an Answer line, so the stop rule did not apply. Right on 19 of 20. 14 tests. |
| 2.2 Both models, 150 cases | `ed0bfc3`, `f38b60a`, `fac72b3`, `bd56418`, `6ba8f33` | 300 rows, 150 per model, exit 0 for the parts that finished. 13 tests. |
| 2.3 49-rule float | `f274550`, `51e368e`, `e06d568`, `75ea113`, `3328e1e`, `25178a1`, `db380fb`, `16678c0` | 5 rows, then the stop rule applied (median 407.20 s per case against 150). Right on 2 of 5. 3 replies were cut at 256 tokens before any `Answer:` line. 17 tests, plus 3 added to `test_policy_llm_reason.py`. |
| 3.1 Summary file | `1564f02`, `9048258`, `95eb166`, `4ce2f2d` | `policy_reason_summary.py` writes three generated blocks in `data/results/RESULTS_policy_reason.md`, and `--check` recomputes them. 100 tests on a hand-counted fixture. |
| 3.2 Passage for the book | `7e95e2c`, `d833826` | Three sentences appended to the Qwen paragraph of heading 4.3 in `DETAILED-OUTLINE.md`. 17 tests added to `test_policy_llm_outline.py` check every number in them against `RESULTS_policy_reason.md`. |

### Results, from `data/results/RESULTS_policy_reason.md`

All figures cover case ids 0 to 149 of the five-rule policy.

- **P4 supported.** Qwen3-1.7B with the reason-first prompt is right on 24 of 36 cases that need `partial` or `deny`, against 2 with the one-word prompt. Exact one-sided McNemar p = 2.38e-07 (22 pairs one way, 0 the other).
- **P5 supported over cases.** Qwen3-0.6B is right on 23 of 36, against 0. p = 1.19e-07.
- **P6 supported.** Qwen3-1.7B is right on 136 of 150 (90.7%, Wilson 95% 84.9 to 94.4). The lower end is above the 76.0% of an always-`full` rule.
- **The 36 cases are 10 distinct sentences** (the 150 hold 81). Over distinct sentences P4 still holds (p = 0.008) and P6 holds by a hair (lower end 88.0% against 87.7%). **P5 does not hold:** 4 discordant sentences cannot give p below 0.0625. P5 rests on the 36-pair reading alone, and the file says so.
- **The prompt costs cases that need `full`.** Qwen3-0.6B is right on 87 of 114 of them and on 110 of 150 overall, 4 below the one-word prompt and the always-`full` rule. Qwen3-1.7B is right on 112 of 114.
- **First token, 36 cases (descriptive, no test).** Qwen3-1.7B: mean p(`full`) 0.9353 in the original order and 0.9993 reversed. Qwen3-0.6B: 0.8880 and 0.5931. `partial` or `deny` is never the top token for Qwen3-0.6B. Listing `full` last did not lower it for Qwen3-1.7B.
- **Reading the replies (10 read by an AI, no human check).** Qwen3-1.7B named the deciding rule in 2 of 5. Two cases have the same reasoning text and different answers, so a right last word is not evidence that the rule was applied.
- **For the book (benefit 3).** Both parts of the failure are present: reasoning first raised the right answers on the 36 hard cases for both models, and the first-token probabilities show a strong `full` preference. Five sentences cannot say how much of each.

## What was deferred

- **Task 2.3, cases 5 to 39 of the 49-rule policy.** The stop rule applied after 5 cases. 3 of the 5 replies were cut at the 256-token budget before any `Answer:` line, because the model walks the 49 rules one by one. A larger budget is another experiment, and the plan does not run it.
- **Link from `RESULTS_policy_llm.md` to `RESULTS_policy_reason.md`.** The plan allows it only after the hosted process ends. The process has ended (`pgrep -f '[p]olicy_llm_hosted.py'` prints nothing), but the link is not a plan task and was not made.
- **The hosted run is still incomplete** (3 models skipped at the daily limit). When it runs again, the hosted block of `RESULTS_policy_llm.md`, one clause of the outline and two assertions of `test_policy_llm_outline.py` need the same three-part update that task 1.2 made.
- **The outline edit is not in git.** `DETAILED-OUTLINE.md` is in Dropbox. Task 3.2's edit sits there, and the tests that read it skip on a machine without the file.

## Issues encountered

- **Hosted process still running during 1.1.** `pgrep policy_llm_hosted` matches `python`, not the script, so the first note said the process had ended. The check is now `pgrep -f '[p]olicy_llm_hosted.py'`, and `fd1736f` added a lock-aware skip.
- **The same summary test failed again after 1.2** because the hosted process had ended and the committed block was out of date. It was fixed by the three-part update above.
- **`--end` missing in 2.2.** `policy_llm_reason.py` runs to the end of `cases.jsonl` (300 cases) without `--end`. The plan and the module docstring now say to pass `--end 150`.
- **The 2.2 run was long.** Load reached 255 because of other projects' processes, which were left alone. Qwen3-0.6B took 183 to 253 s per case while a build ran. The 2-hour limit of a background task stopped the first part at case 144, and `--resume` finished it.
- **Repeated case sentences** (found in 2.1). The 36 non-`full` cases are 10 sentences, so the pre-registered tests are too optimistic. 3.1 added the counts over distinct sentences beside them.
- **A duplicate test name in 3.2** silently replaced an existing test. The new test was renamed, and `test_no_two_tests_in_this_file_share_a_name` now guards it.
- **A log sentence broken across two lines** (2.1) failed 5 tests on the real log. The log was regenerated.

## Verification

Run on 2026-11-12 after the last task commit (load 4.7, swap 1.9 of 3 GB):

- `.venv/bin/python -m pytest -q`, the whole suite: **1885 passed in 138.8 s**, 0 skipped, so the tests that read the Dropbox outline ran.
- `policy_reason_summary.py --check` and `policy_llm_summary.py --check`: both exit 0, and every generated block matches a fresh recomputation.
- Every commit hash cited in the plan resolves (`git cat-file -e`).
- The outline passage is in `DETAILED-OUTLINE.md` once (`grep -c` gives 1).
- No hosted file, `policy_llm_results.jsonl` or `RESULTS_policy_llm.md` was edited by this plan, except the regeneration of the hosted block described in task 1.2.

## Issue ledger

The repo keeps none. There is no `ISSUES.md`, `TODO.md`, `ROADMAP.md`, `CHANGELOG` or `docs/*issue*.md`. The only tracker is the plan file itself, where this run set the `[x]` marks and filled in the commit refs of each task. The task 3.2 entry said "not yet committed" and now gives `7e95e2c` and `d833826`. No ledger entry was created, none was closed, and no remote tracker (GitHub or Jira) is named in the plan. `docs/policy_llm_plan_summary.md` is the summary of the earlier plan, and it was left untouched.

## Why execution stopped

Complete. All 7 tasks are `[x]`, the acceptance criteria were checked on the files, and the whole suite passes. The edit to the plan file (the 3.2 entry) and this summary are in the working tree and not committed.
