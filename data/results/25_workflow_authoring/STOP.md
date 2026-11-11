# Stop: the full runtime baseline is projected at 1,143.8 minutes

Task 2.2 of `docs/workflow_authoring_plan.md` says: if the projection is above 240 minutes, write this file and do not run the full baseline. The projection is 1,143.8 minutes, which is 19.1 hours and 4.8 times the limit. The full run was not launched.

## The measurement

`runtime_baseline.py --limit 3` ran 9 generations (3 cases in 3 wordings) on 2026-11-11 from 05:06 to 05:13 UTC. `probe_summary.py` turned the raw lines into `runtime_probe.json`. The numbers are copied from that file.

| Quantity | Value |
|---|---|
| Seconds per generation, mean | 44.332 |
| Seconds per generation, median | 43.145 |
| Seconds per generation, fastest | 33.364 |
| Seconds per generation, slowest (the first one, which includes warm-up) | 66.724 |
| Projected minutes for 1,548 generations at the mean | 1,143.8 |
| Projected minutes at the fastest generation | 860.8 |
| Seconds per generation the 240-minute limit allows | 9.302 |

The model loaded in 38.8 s and is not part of those seconds. All 9 prompts were 429 to 444 tokens and every reply was 2 tokens, so the time is the prompt pass, and the other 1,539 prompts have the same length.

## Why the number can be trusted as a reason to stop

The machine was busy. The load average was 15.4, 24.6 and 25.5 when the probe started and moved between 14 and 31 during it. Swap was 2,400 of 4,096 MB before the model loaded and about 4,400 MB after. Torch used 2 threads. That inflates the seconds. It cannot account for a factor of 4.8: the fastest of the 9 generations, 33.4 s, is still 3.6 times slower than the 9.3 s that the limit needs. Nothing of this run was running at the same time, and no other torch job of this plan was running.

## What the probe replies showed

All 9 replies were the single word `full`, none was invalid, and none hit the 8-token limit. 3 of 9 match the policy function (the three airline-cancelled cases, where `full` is correct). The other 6 are the day-1 cases where the customer cancelled, where the policy says `deny`. This is 3 cases at one day count, so it says nothing about accuracy over the 516 cases. It is only the reason the probe's raw lines are kept inside `runtime_probe.json`.

## What was done and what was not

- Tasks 2.3 (`analyze.py`, `results.json`) and 3.1 (the 49-rule policy) are marked `[~]` in the plan with this reason, as the plan directs.
- `runtime_outputs.jsonl` held only the 9 probe lines. They are copied whole into `runtime_probe.json` (key `generations`) and were removed from `runtime_outputs.jsonl`, which was then deleted because it was empty.
- `runtime_manifest.json` keeps the probe run's entry. `runtime_probe.log` is the probe's log.
- No `LAUNCH.md` and no `runtime.log`: the detached session `wf25` was never started.

## What would reopen it

These change the plan, so they are the author's decision and were not done:

1. A faster setting for the same model that reaches 9.3 s per generation or less, for example more torch threads on an idle machine, or another device. The probe used the plan's setting (`float32`, 2 threads, `Qwen/Qwen3-1.7B` from the cache).
2. Fewer cases. At 44.3 s per generation, `--limit 100` (the 16 boundary cases and 84 random ones, 300 generations) would take about 221.7 minutes. That breaks the plan's 500 random cases and the exact count of 516.
3. A longer limit than 240 minutes. At the mean, the full run needs 19.1 hours.

Task 3.1 does not use torch (it calls `claude -p`), so it does not depend on the runtime run. The plan still drops it together with 2.3. To bring it back, change its `[~]` to `[ ]`.
