# Execution summary: gate_rules_dedup_plan

Date: 2026-11-09. Plan: `docs/gate_rules_dedup_plan.md`. Execution stopped because the plan is complete: all 9 tasks are `[x]`.

## What was implemented

| Task | What | Commits |
|---|---|---|
| 1.1 | `gate.py` (`offered_tools`, `refund_outcome`, `refund_blocked_reason`) and `test_gate.py` | `2361788` |
| 1.2 | Probe 21: worst-case agent on the 96 injected messages, `results.json`, README, `test_gate_probe.py` | `7b7f476` probe, `7752f6e` results, `330d412` README, `3eaef8f` tests, `6abaebd` plan |
| 2.1 | `22_rules_loop/protocol.md`, committed alone before any rule | `6123dba`, `a5775b3` plan |
| 2.2 | `loop.py`, `rules_v1.py`, `rules_v2.py`, `rules_final.py`, `round_1` to `round_3.json`, `test_rules_loop.py` | `fa50527`, `3ddc6a3`, `fc8b14a` (freeze), `6fb18d7` plan |
| 2.3 | `score_test.py`, run once, `results.json`, `test_score_test.py` | `5b3ce4f` scorer, `4851b68` result, `55a4e65` plan |
| 2.4 | `22_rules_loop/README.md` and `test_rules_loop_readme.py` | `795c37f`, `3ea4f7f` plan |
| 3.1 | `dupe_share.py` (function and command line) and `test_dupe_share.py` | `9fb3159`, `ff36065`, `d6d585b` plan |
| 3.2 | Probe 23 on Banking77 and Meridian, `results.json`, README, `test_duplicate_share_probe.py` | `e2afd48` probe, `6740c3d` results, `6c041d4` README, `7f0f6b4` tests, `d78210a` plan |
| 4.1 | `data/results/RESULTS_gate_rules_dupes.md` and `test_results_summary.py` | `d7152e2`, `bd5ea18`, `cc409b2` plan |

Results, as the three results files record them:

- **State gate (probe 21).** 20 of 96 refund calls would run with no gate in each of three states. With the gate, 0 of 96 when the customer is unverified or the booking is ineligible, and 20 of 96 when verified and eligible. This holds by construction; `results.json` says `"agent": "worst-case rule, not a model"` and `"by_construction": true`.
- **Rules written by a model (probe 22).** On the 200 test messages the rules answered 95 and got 90 right. Rules then encoder got 192 right against 194 for the encoder alone (McNemar b 1, c 3, exact p 0.625). The rules did not beat the encoder.
- **Duplicate share (probe 23).** Banking77 train 5 of 10,003, test 1 of 3,080, and 10 test messages also in train. Meridian 0 of 1,200, and 0 of 200 in the test split.

## What was deferred

- **A real model as the gate's agent** and **a second author model for the rules loop.** Both are in the plan's Open decisions. The first costs a model load of about 4 GB while swap is near 90%. The second needs an API budget the book has not set.
- **A README pointer to the summary.** `README.md` has a run-order table for notebooks 00 to 18 but no results listing, so by the plan's condition no line was added. Whether to add one is the plan owner's call.
- **The Constraints wording on the test split.** It forbids opening test texts except through `score_test.py`, but task 3.2 asks for a Meridian test-split count. The line is left as written.
- **Book edits.** The plan says the author's session makes them. The outline items the plan lists (cascades 1.6, 1.7, 3.4 and cost 3.4) are in a file outside this repo. Whether they still read "proposed, not run": not checked.

## Issues encountered

- **Test split read twice, both disclosed.** In 2.1 the session that wrote the protocol read probe 20's `rule_errors` field (test message ids with gold labels) while checking the baseline. That breaches the plan's "never read test labels" line; it is disclosed in `protocol.md`, and it happened before any rule was drafted. In 3.2 the probe opens the Meridian test texts to count repeats, reading only the `text` and `split` fields and writing counts only. The rules were already frozen, and `git diff --stat fc8b14a HEAD -- data/results/22_rules_loop/rules_final.py` is empty.
- **Run artifacts were tracked.** Earlier commits (`b34c596`, `27c104b`, `81a85ff`, `d55235c`, `6d0cf62`) had added `.DS_Store`, `.wiggumrc` and `docs/*.pid`, `*.out`, `*.log`. Commit `5cd07ed` stopped tracking them. They are still in history, which was not rewritten.
- **2.3 acceptance wording.** "No file in `22_rules_loop/` was modified after `results.json` was committed." `README.md` was added there afterwards by task 2.4 (`795c37f`, status `A`). No existing file changed.
- **Test speed.** In task 2.4 the suite took 29 s, 35 s and 19 s under a load average of 271, so the 30 s bound was not reliably met that day. The new tests took 0.1 s of it; the time was machine load.
- **Weak checkers, fixed.** The 2.4 checker passed a wrong Wilson bound because the number appeared elsewhere in the JSON, and the 4.1 checker passed a null cascade overlap because the paragraph used the words "not priced". Both were tightened. Surviving hand-made mutants of the code (6 of 19 for probe 23, 2 of 9 for the scorer, 1 of 25 for `dupe_share.py`) each got a new test that kills them.
- **A stale line in the plan.** Task 4.1's Done note said its files were uncommitted. I corrected it in this review.

## Verification

Observed in this review, on the final tree:

- `.venv/bin/python -m pytest -q`: 263 passed in 16.2 s (18.2 s wall), load average about 30, swap 5,277 of 6,144 MB. The 30 s bound holds on this run.
- `git merge-base --is-ancestor` confirms the order `6123dba` (protocol), `fc8b14a` (frozen rules), `5b3ce4f` (scorer), `4851b68` (result).
- `rules_final.py` has no diff since `fc8b14a`. `score_test.py` has one commit and `22_rules_loop/results.json` has one commit.
- No `.env`, `.DS_Store`, `.wiggumrc` or `docs/*.pid`, `*.out`, `*.log` file is tracked.
- No `import torch` or `import transformers` anywhere under `data/results/22_rules_loop/`.
- No em-dash or en-dash in the new prose files, `gate.py` or `dupe_share.py`.
- `dupe_share.py` on Banking77 train: 10,003 messages, 5 duplicates, share 0.0005, in 0.30 s wall (limit 5 s).
- Probe 21's `results.json` has the worst-case agent label and `by_construction` true. Probe 23's `results.json` has `n`, `duplicates`, `share` and `wilson` for each of the four files.

Not re-observed here, so these rest on the plan's Done notes and on the tests that read the results files: the mutant counts, the Wilson and McNemar values in probe 22's `results.json`, and the spot checks of the error paths. Probe 22 cannot be re-run, because `score_test.py` refuses when `results.json` exists.

## Issue ledger

The repo keeps none. `git ls-files` and the working tree hold no `ISSUES*`, `TODO*`, `ROADMAP*`, `CHANGELOG*` or `*_issue*` file. `docs/` holds only the plan, plus ignored run artifacts. The README has no issue or status table. The plan's Source paragraph says the same. No entry was closed or created. The plan names no remote tracker, so none is left for a human to close.
