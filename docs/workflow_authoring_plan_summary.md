# Execution summary: workflow authoring (probe 25)

Plan: `docs/workflow_authoring_plan.md`. Date: 2026-11-11. Execution stopped because: complete. Every task is in a terminal state (5 done, 2 dropped). "Complete" does not mean all three expected benefits were delivered. Benefit 1 is delivered. Benefits 2 and 3 have no result, because the plan's stop rule in task 2.2 dropped the tasks they depend on.

## What was implemented

| Task | State | Commits | Result |
|---|---|---|---|
| 1.1 Protocol, policy prose, wordings | done `[x]` | `25b6adc` (protocol, `policy_small.md`, `wordings.py`), `01f14d2` (tests, plan marked done) | `protocol.md` was committed alone before any code. The domain is 366 x 2 x 2 x 2 = 2,928 states. 500 development states (seed 11) and 516 runtime cases (seed 23) were drawn and their counts written into the protocol. |
| 1.2 Flow loader, interpreter, validator | done `[x]` | `4c13d79` | `flow.py` runs a flow with no model and validates it (references exist, every path ends, no cycle, all states covered, no unverified state reaches an outcome). A hand-written flow agrees with the policy function on 0 of 2,928 states; moving its 14 to 13 gives 1 disagreement; a flow that skips `check_verified` leaks 1,464 unverified states. |
| 1.3 Authoring call and freeze | done `[x]` | `bde9273` | `author.py` called `claude -p --model claude-sonnet-5-5` once, with tools disabled. The first attempt passed the validator. The log names the model id as `claude-sonnet-5-5`, 1 turn, no permission denials. 5.1 s wall, 272 output tokens, $0.0094795. 1 of the 8 allowed calls used. The flow is frozen in `flow_final.json`. |
| 1.4 Exhaustive check | done `[x]` | `0a440cf` | `flow_results.json`: 2,928 states, 0 disagreements, validator ok (2,928 states reach a terminal node, 0 unverified states reach an outcome), 0 of 16 boundary combinations differ. A mutation check (`d14` from 14 to 13) gives 1 differing state, so the comparison is shown able to fail. |
| 2.1 Runtime baseline script | done `[x]` | `9934268` | `runtime_baseline.py` loads `Qwen/Qwen3-1.7B` offline from the cache, with no thinking, greedy decoding and at most 8 new tokens. It builds 516 cases in 3 wordings (1,548 generations), appends one flushed line per generation and resumes. An always-`full` decider is right on 505 of 516 cases, so any accuracy would have to be read against that. |
| 2.2 Timing probe | done `[x]` (stop branch) | `4db34c4` (`probe_summary.py`), `af1f217` (tests), `8bafe40` (log), `e3df72c` (manifest), `fe40986` (`runtime_probe.json`), `fd183c2` (`STOP.md`), `12e94f0` (plan marked) | `--limit 3` ran 9 generations: mean 44.332 s, fastest 33.364 s. The projection is 1,143.8 minutes against the 240-minute limit (860.8 at the fastest generation; the limit allows 9.302 s). All 9 replies were `full`; 3 of 9 match the policy function. The plan told the run to stop, so `STOP.md` was written and the full run never started. |
| 4.1 Write-up | done `[x]` | `64bb827` (`RESULTS_workflow_authoring.md`), `4287f37` (`25_workflow_authoring/README.md`), `cb1b9e8` (23 tests), `664e869` (plan marked) | The summary opens on result 1 and reports results 2 and 3 as having no result, with the reason. It names `claude-sonnet-5-5`. Its numbers (2928, 44.332, 1143.8, 860.8, 9.302 and the flow's SHA-256) are checked against the JSON files by tests. |

Task 2.2 is `[x]` because its own instruction covers both outcomes: run the probe, write `runtime_probe.json`, and if the projection is above 240 minutes write `STOP.md` and drop 2.3 and 3.1. It did that. It does not mean the runtime baseline ran.

The plan files needed no change in this step. Every finished task was already `[x]` (each was marked in the commit that delivered it) and the two dropped tasks stay `[~]`.

## What was dropped

- [~] 2.3 When `runtime_outputs.jsonl` has 1,548 lines (the supervisor may relaunch the session; the script resumes), write `analyze.py` and run it. It writes `results.json` with: the runtime model's accuracy against the policy function over the 516 cases and per wording (Wilson 95% intervals; intervals treat cases as independent), accuracy on the 16 boundary combinations; the share of cases for which the three wordings gave three different outcomes and the share for which all three agreed; an exact McNemar test of the runtime model against the frozen flow on the cases where exactly one is right (the flow is right on all of them if `disagreements` is 0, and then the test is trivial: say so); tokens (prompt plus generated) and seconds per 1,000 decisions for the flow interpreter, the runtime model and the authoring calls (authoring cost once, divided by 1,000 and by 1,000,000 decisions as two columns).
  Dropped: task 2.2 projected the full runtime baseline at 1,143.8 minutes, above the 240-minute limit, so the baseline did not run and there is no `runtime_outputs.jsonl` to analyze. The number and the measurement are in `STOP.md` and `runtime_probe.json`.
- [~] 3.1 Read cells 10 to 13 of `07_policy_check.ipynb` (the generated policy of 48 rules plus the 49th rule that conflicts at one boundary value, and the first-match priority semantics). Render the 49 rules as prose in `policy_big.md` with a deterministic script (`render_big.py`), stating the priority semantics in one sentence exactly as the notebook defines them, and do not mention the conflict. Run `author.py` for the big policy (the call budget in the protocol still applies; if the semantics cannot be stated unambiguously in prose, write `NOTE.md` saying why and mark this task `[~]` with the reason). Compare the frozen big flow with the notebook's outcome function on every state of its domain, report the number of disagreements and which outcome the flow gives at the conflicting boundary, and record whether the authoring model's reply mentions a conflict, overlap or ambiguity (quote the sentence if it does). Write `big_results.json` and commit the frozen big flow before running the comparison.
  Dropped: task 2.2 projected the full runtime baseline at 1,143.8 minutes, above the 240-minute limit, and its rule drops this task together with 2.3. The task itself does not use torch (it calls `claude -p`), so the author can bring it back by changing `[~]` to `[ ]`; benefit 3 has no result until then. See `STOP.md`.

The two lines stay `[~]`. That is the terminal dropped state, not pending work.

## What was deferred

- Nothing was deferred inside the tasks that ran.
- The plan's three open decisions were not started, as the plan said: a strong runtime baseline from a named API model (no budget, no `anthropic` package in this repo), reopening the runtime baseline or bringing task 3.1 back, and a second authoring model. `docs/openrouter_baseline_plan.md` extends this plan with zero-price OpenRouter models as a runtime baseline; its tasks are all `[ ]` and this run did not touch them.
- If task 3.1 is brought back, the plan notes that the big policy's domain is 1,406,142,720 states, so the exact comparison has to work by partition, not by listing states, and the protocol needs a committed addendum for the method before the authoring call.

## Issues encountered

- **The runtime baseline is 4.8 times over the limit.** 1,143.8 minutes against 240. The machine was busy (load average 15 to 25, swap 2,400 of 4,096 MB before the model loaded). That inflates the seconds but cannot explain the gap: the fastest generation, 33.364 s, is still 3.6 times the 9.302 s the limit allows. `STOP.md` lists what would reopen it (a faster setting, fewer cases or a longer limit). Those change the plan, so they are the author's decision.
- **The plan names files that do not exist.** The signals of benefits 1 to 3 and the acceptance of task 4.1 name `results.json` and `big_results.json`. Neither exists, because 2.3 and 3.1 are dropped. The exhaustive result for benefit 1 is in `flow_results.json` instead. A reader who looks for the literal file named in benefit 1's signal will not find it.
- **Two numbers in the write-up are not in any result file.** The development-set counts of the mutation table and the interpreter's time per 1,000 decisions (0.0135 s to 0.0205 s over four runs, at load average 27) were re-measured while writing task 4.1. The command is in `25_workflow_authoring/README.md`.
- **Uncommitted file not from this run.** `docs/ncm_chain.err` shows as modified. The chain process writes it. The plan forbids committing run artifacts under `docs/`, but earlier commits in this chain did include it (for example `655dadb`). This step left it alone.
- **This summary is not committed.** The task asked for the file, not for a commit.

## Verification results

- `.venv/bin/python -m pytest -q test_workflow_authoring.py`: 334 passed in 6.29 s. `grep -c "import torch" test_workflow_authoring.py`: 0.
- `.venv/bin/python -m pytest -q` on the tree at `655dadb`: 1117 passed in 40.35 s.
- Run for this summary at swap 3,033 of 4,096 MB (74%) and load average 5.68, so below the plan's 95% swap threshold.
- Observed in the result files: `flow_results.json` has `states` 2928, `disagreements` 0, `passed` true, `mutation_caught` true, `mutation_disagreements` 1. `runtime_probe.json` has `projected_minutes` 1143.8, `limit_minutes` 240, `decision` `stop`, `outcomes` 9 `full`, 0 `partial`, 0 `deny`, 0 `invalid`.
- Not verified, because it never ran: any accuracy of the runtime model over the 516 cases, the agreement across wordings, the McNemar test, the cost per 1,000 decisions of the runtime model, and anything about the 49-rule policy (disagreements, the outcome at the conflicting boundary, whether the model notices the conflict). The 9 probe replies are not an accuracy result.
- What result 1 does not show: one policy of five rules, where a plain function is cheaper than any flow; one authoring model; one run; no check that the policy prose matches the business's intent; wordings written by us. The runtime baseline named in the plan is the book's small-model tier, not an LLM-tier model.

## Issue ledger

- This repo keeps no issue ledger. The plan says so ("This repo keeps no issue ledger; the result files are the record"), and a search found no ISSUES.md, TODO.md, ROADMAP.md, CHANGELOG or `docs/*issue*` file, tracked or untracked. `docs/queue.txt` is the list of plans for the chain to run, not a ledger, and has no per-task status. No entry was created or backfilled.
- Closed: none.
- Still open: the plan's three open decisions (a strong runtime baseline, reopening the runtime baseline or bringing 3.1 back, a second author model). They are plan notes, not ledger rows, and were left untouched. Tasks 2.3 and 3.1 are `[~]` and did not ship, so benefits 2 and 3 are open.
- No remote tracker (GitHub or Jira) is named in the plan, so there is nothing to close.

## To resume

To bring back task 3.1, which does not need torch, change `[~]` to `[ ]` on that line in the plan, then add the partition method for the exact comparison to the protocol in a committed addendum before the first authoring call. To reopen the runtime baseline, decide the setting or the limit first (see `STOP.md`), then change `[~]` to `[ ]` on task 2.3 and relaunch `runtime_baseline.py`. The authoring budget has 7 of 8 calls left.
