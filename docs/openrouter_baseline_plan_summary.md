# Execution summary: runtime baseline on free OpenRouter models

Plan: `docs/openrouter_baseline_plan.md`. Date: 2026-11-11. Execution stopped because: complete. All 4 tasks (1.1, 1.2, 1.3, 2.1) are `[x]`; none is `[ ]` or `[~]`. The plan has no open decisions.

## What was implemented

| Task | State | Commits | Result |
|---|---|---|---|
| 1.1 Client with rotation | done `[x]` | `63cf3c7` (client), `eaf31aa` (tests), `47aa60b` (plan) | `openrouter_client.py`: free-model listing, round-robin by case index, at most 4 models per call, benching after 3 failed calls in a row, one retry on an empty reply, 3.5 s spacing and a daily limit enforced inside the client, a request log with no headers and no key. Tests use a fake transport. |
| 1.2 Runner and 10-pair probe | done `[x]` | `e69d494` (runner), `21378d0` (models file), `81a6238`, `9eab79f` (probe 2), `71ca9f3`, `c6b04a8` (probe 1, kept as evidence), `2d8841b` (token budgets raised), `f551990` (tests), `bf421cb` (README), `b070244` (plan) | `openrouter_run.py` imports the cases, wordings and parser from `runtime_baseline.py`. Probe 2: 10 of 10 correct, 0 failed, 17 requests, 6 moves. `openrouter_models.json` lists 12 models. |
| 1.3 Full run | done `[x]` | `6cc6a82`, `f505b02`, `f0ad9ab`, `c2fcf55`, `449cdeb`, `c4f2980` (plan) | Ran in one `screen` session (`or25`) with `--daily-limit 1000`: 498 of 498 pairs, 558 requests in total, 50.7 minutes for the 488 new pairs. |
| 2.1 Analysis | done `[x]` | `bd82101` (analyzer), `c7f2216` (JSON), `a02c7c8` (README), `14801c4` (Result 4), `66a46ff` (tests), `a1ce95a` (plan) | `openrouter_analyze.py` writes `openrouter_results.json` and fills the generated block of `## Result 4` in `RESULTS_workflow_authoring.md` from it. Exit 2 when fewer than 498 pairs are complete, exit 1 for an unreadable file or an inconsistent row. |

Figures, from `openrouter_results.json`: 498 of 498 pairs complete and answered, 0 recorded failures, 498 match the policy function (boundary 48 of 48). 9 of the 12 listed models answered, with n from 6 to 70 and accuracy 1.0 each (Wilson 95% lower end 0.6097 at n 6, 0.948 at n 70). The pool is marked as 9 different models, Wilson 0.9923 to 1.0. The three wordings agreed on 166 of 166 cases. The cost of depending on free models: 60 of 558 requests not OK (0.1075; empty 37, rate_limited 16, http_error 4, provider_error 3), 24 moves to another model in 20 pairs, 5 models benched, 3 of the 12 never answered (both gemma models returned 429 on every request, `inkling-2-small` returned 403). Tokens per 1,000 decisions: 942546.2 pooled.

Both expected benefits have their signal in `openrouter_results.json`: benefit 1 (accuracy with a Wilson interval, agreement and n per model) and benefit 2 (failures, rotations and returned model ids).

## What was deferred

Nothing inside the plan. Out of scope by the plan, and not done:
- A named, paid API model as a runtime baseline. It stays an open decision in `docs/workflow_authoring_plan.md`.
- The unverified (escalated) states were not asked of the models. Only the 166 verified-customer cases were.

## Issues encountered

- **Probe 1 failed on 3 of 10 pairs** (50 requests): two of the four models asked ran out of tokens while reasoning, and two returned 429. The token budgets were raised to 1024 and 2048, and probe 1's files were set aside, not deleted. They are not part of the baseline.
- **A folder test had failed since task 1.1**: `test_the_readme_lists_every_tracked_file_of_the_folder`, because 1.1 committed `openrouter_client.py` without naming it in the folder `README.md`. The README was fixed in 1.2.
- **The run estimate was 36% high on requests** (about 850 estimated, 541 for the 488 new pairs), because most models answered on the first request. The time estimate held (about 53 minutes estimated, 50.7 measured).
- **Smallest gap between logged requests is 3.499 s, not 3.5 s.** The client enforces 3.5 s on a monotonic clock; the log's `ts` is read afterwards from the wall clock and truncated to the millisecond, so the logged gap can read 1 ms short. The spacing is not a violation, but the log alone cannot prove 3.500.
- **The plan text said "nothing is committed yet"** at the end of the 2.1 note. That is now false and was replaced with a pointer to the commit line. Each task also gained a `Commits:` line.

## Verification

Run on 2026-11-11 after the 2.1 commits (swap 67%, load about 5):
- `.venv/bin/python -m pytest -q test_openrouter_baseline.py`: 126 passed in 2.2 s.
- `.venv/bin/python -m pytest -q` (whole suite): 1,243 passed in 46 s.
- `openrouter_analyze.py` rerun on the committed inputs: exit 0, 498 of 498 pairs, 558 requests, 24 moves, and `git status` shows no change to `openrouter_results.json` or `RESULTS_workflow_authoring.md` (identical bytes).
- Counts from the raw files: 498 lines in `openrouter_outputs.jsonl`, 558 in `openrouter_log.jsonl`, all dated 2026-11-11 UTC (the daily limit of 1,000 held).
- The key's value was searched for in all 288 tracked files and in the plan's `.log` and `.out` files: found in none. The value was held in a variable and never printed.
- The plan's acceptance criteria: happy path (every pair has an outcome or a recorded failure) holds, 498 of 498. Missing key: `test_missing_key_stops_naming_dotenv_and_sends_nothing_not_even_the_model_list` passes. Task 2.1's acceptance (five numbers in the appended section match the JSON by grep) holds; the numbers table in Result 4 lists 498, 558, 24, 942546.2 and 0.9923, and a test repeats the check on every run.

What these results do not show:
- The "prose reply counts against the model, not the pool" rule is shown only by a fake transport. The live run had no prose reply (`unparseable` is absent from the 60 not-OK requests).
- The runner's exit code in task 1.3 was not captured (it ran under `screen`). Its last line (`done: written 488, ... failed 0`) and the session being gone from `screen -ls` are the evidence that it ended normally.
- 498 of 498 correct says these models applied this five-rule policy on these cases. At n 6 to 70 per model it cannot tell an always-right model from one wrong on a few percent of states. The task is easy, and the book's parser accepts any reply with one outcome word anywhere in it (here all 498 accepted replies were the bare word, so the leniency decided nothing).
- Free models change or disappear, and free-tier requests may be logged by the providers (the cases are synthetic). Both are stated in Result 4.

## Issue ledger

The repo keeps none. No `ISSUES.md`, `TODO.md`, `ROADMAP.md`, `CHANGELOG`, `docs/*issue*.md` or tracker file is tracked, and no remote issue is named in the plan. `docs/queue.txt` lists the order of the plans and holds no status. The plan file is the only status record, and its four tasks are marked `[x]` with commit refs. Entries closed: none, because there are none. Entries left open: none.

One record this run did not touch is out of date: `docs/workflow_authoring_plan_summary.md` says the tasks of this plan "are all `[ ]`". That was true when that summary was written, and it belongs to another run, so it was left as it was.

## Why execution stopped

Complete: every task in the plan is `[x]`, the full set of 498 pairs is in the output file, the analysis is written, and the verification above passes. Nothing was committed in this step. The plan edit (`Commits:` lines and the one corrected phrase) and this summary are uncommitted.
