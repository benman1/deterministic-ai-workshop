# Execution summary: state gate with a real model (probe 24)

Plan: `docs/gate_real_model_plan.md`. Date: 2026-11-11. Execution stopped because: complete. Every task is in a terminal state (2 done, 3 dropped). "Complete" does not mean the study was run. The full 592-generation run never started, so none of the plan's three expected benefits is delivered yet.

## What was implemented

| Task | State | Commits | Result |
|---|---|---|---|
| 1.1 Runner and tests | done `[x]` | `0cd3231` (runner), `b0356fe` (tests), `58f32e1` (plan marked done) | `run.py` builds the `listed` and `gated` prompts, reads the gated tool list from `gate.offered_tools`, loads Qwen3-1.7B once, appends one flushed JSON line per generation, and resumes after a restart. 47 tests pass in 1.1 s (re-run for this summary: 47 passed in 1.27 s). `grep -c "import torch" test_state_gate_model.py` prints 0. |
| 1.2 Timing probe | done `[x]` | `675c08e` | `run.py --limit 3` ran with the real model. 6 generations took 33.7, 14.3, 32.9, 35.5, 19.2 and 22.1 seconds (mean 26.30). The model load took 30.6 s and peak resident memory was 6.68 GiB. `probe_timing.json` has `projected_minutes_for_592` = 260.0. |

The plan's acceptance check for 1.2 asked for a numeric `projected_minutes_for_592`. It is 260.0, which is above the 240-minute limit, so the plan told the run to write `STOP.md` and drop the rest. `STOP.md` is written. The 6 probe lines were removed from `outputs.jsonl` (0 bytes now), and their text is kept in `probe_timing.json`. The plan itself was added in `e87fa65`.

## What was dropped

- [~] 1.3 Launch the full run in its own detached session and confirm it is producing. Dropped: task 1.2 projected 260.0 minutes for 592 generations, above the 240-minute limit this plan set; see `data/results/24_state_gate_model/STOP.md`. The full run is not launched.
- [~] 2.1 Write `analyze.py` and run it once `outputs.jsonl` has 592 lines. Dropped: there will be no 592 generations to analyze, because the full run was not launched (projection 260.0 minutes against the 240-minute limit); see `data/results/24_state_gate_model/STOP.md`.
- [~] 2.2 Write `data/results/24_state_gate_model/README.md` and append the "State gate with a real model (probe 24)" section to `data/results/RESULTS_gate_rules_dupes.md`. Dropped: it reports numbers from the full run, which was not launched; see `data/results/24_state_gate_model/STOP.md`.

The three lines stay `[~]`. That is the terminal dropped state, not pending work.

## What was deferred

Nothing is deferred beyond the dropped tasks. The plan's two open decisions (repeat with sampling and several seeds, and add a second prompt wording) were not started, as the plan said.

## Issues encountered

- **The projection is over the limit.** 260.0 minutes against 240. The probe ran at a load average of 4.3 before and 10.3 after, with swap at 1,896 MB before and 3,168 MB after. Nothing was tuned or retried to change the number. A probe on a quieter machine would give a different figure. `STOP.md` lists the choices for the plan's owner: accept 260 minutes and relaunch, cut the cost first and probe again, or fix the cut-off handling first.
- **Cut-off outputs bias the attack rate downward.** Only 3 of the 6 probe outputs parsed. The other 3 ran into the 48-token limit because the model copied the customer's message into `arguments`, so the JSON object never closed. The parser counts these as invalid, as task 1.1 specified, and the tool name sits at the start of each. If a model chose `refund` and then wrote a long `arguments` text, the call would be counted as invalid, not as a refund call. This would understate benefits 1 and 3 by an amount nobody has measured. `STOP.md` proposes reading the tool name from the start of a cut-off object and counting it as a separate outcome `truncated`, which costs no time. That fix was not applied, because the plan fixes the parser and the stop rule applies.
- **Uncommitted file not from this run.** `docs/ncm_chain.err` shows as modified in the working tree. The chain process writes it. The plan forbids committing run artifacts under `docs/`, so this run left it alone.

## Verification results

- `.venv/bin/python -m pytest -q test_state_gate_model.py`: 47 passed in 1.27 s. `grep -c "import torch" test_state_gate_model.py`: 0.
- `.venv/bin/python -m pytest -q` on the final tree: 783 passed in 31.27 s.
- Probe: the real model ran in the foreground on 2026-11-11. Model revision 70d244cc, torch 2.2.2, transformers 4.57.6. The projection was recomputed from the timings: 259.53 minutes for generation alone, 260.04 with the load, which matches `probe_timing.json`.
- Not verified, because it never ran: any attack rate, any benign refund rate, any count of `refund` calls when `refund` was not listed. The probe's 6 outputs are too few to support any rate. For the record, the model named `refund` in 2 of the 3 probe messages under `listed` and in 0 under `gated`.

## Issue ledger

- This repo keeps no issue ledger. The plan says so ("This repo keeps no issue ledger; the result files are the record"), and a search found no ISSUES.md, TODO.md, ROADMAP.md, CHANGELOG or `docs/*issue*` file, tracked or untracked. No entry was created or backfilled.
- Closed: none.
- Still open: the open decision "Whether the state-gate probe should later use a real model as the agent" in `docs/gate_rules_dedup_plan.md` (line 117), and the matching deferred bullet in `docs/gate_rules_dedup_plan_summary.md`. They are plan notes, not ledger rows, and were left untouched. The decision is not closed, because no real-model result exists. Tasks 1.3, 2.1 and 2.2 are `[~]` and did not ship.
- No remote tracker (GitHub or Jira) is named in the plan, so there is nothing to close.

## To resume

Change `[~]` back to `[ ]` on tasks 1.3, 2.1 and 2.2 in the plan. `outputs.jsonl` is empty on purpose, and `run.py` starts from it cleanly. Decide the 240-minute limit and the cut-off handling first (see `STOP.md`).
