# 25_workflow_authoring: an LLM drafts the refund flow, a program runs it

Plan: `docs/workflow_authoring_plan.md`. Results and what they do and do not show: `data/results/RESULTS_workflow_authoring.md`. This file says what is in the folder, which commit holds each file, how to run each step, and where the run departed from the plan.

## Status

| Phase | Task | State |
|---|---|---|
| 1 Protocol, validator, authoring, exhaustive check | 1.1 to 1.4 | done: the frozen flow differs from the policy function on 0 of 2928 states |
| 2 Runtime baseline | 2.1, 2.2 | done: the 9-generation probe projected 1143.8 minutes, above the 240-minute limit, so `STOP.md` was written and the full run never started |
| 2 Runtime baseline | 2.3 | `[~]` dropped by the stop rule of 2.2: no `runtime_outputs.jsonl`, no `analyze.py`, no `results.json` |
| 3 The 49-rule policy | 3.1 | `[~]` dropped by the same rule: no `policy_big.md`, no `flow_big_final.json`, no `big_results.json` |
| 4 Record | 4.1 | this file and the results summary |

The authoring model is `claude-sonnet-5-5`, exactly as the tool returned it in `author_log.jsonl` (`model_ids`). The log shows 1 call, `num_turns` 1 and no permission denials, so the call made no tool use.

## Files and the commit that last changed each

| File | Last commit | What it is |
|---|---|---|
| `protocol.md` | `25b6adc` | the rules fixed before any code: policy, state domain, flow schema, attempt limit, what counts as a pass |
| `policy_small.md` | `25b6adc` | the five refund rules in prose, shown to the authoring model |
| `wordings.py` | `25b6adc` | three ways to write one case (sentence, short, terse) for the runtime baseline |
| `flow.py` | `4c13d79` | the loader, interpreter and validator for flows, and the list of 2928 states |
| `author.py` | `bde9273` | calls `claude-sonnet-5-5` through `claude -p`, validates the reply, revises up to 2 times, freezes the flow |
| `flow_final.json` | `bde9273` | the frozen flow; it does not change |
| `author_log.jsonl` | `bde9273` | every prompt, reply, usage and model id of the authoring calls (1 line) |
| `evaluate_flow.py` | `0a440cf` | the exhaustive check of the frozen flow on every state, with the mutation check |
| `flow_results.json` | `0a440cf` | its output: disagreements, validator findings, 16 boundary combinations, mutation check |
| `runtime_baseline.py` | `9934268` | asks `Qwen/Qwen3-1.7B` to apply the policy to 516 cases in 3 wordings, resumable |
| `probe_summary.py` | `4db34c4` | projects the full run's minutes from the 3-case probe and applies the 240-minute rule |
| `runtime_probe.json` | `fe40986` | the projection and the 9 raw probe records |
| `runtime_probe.log` | `8bafe40` | the probe's log, one line per generation |
| `runtime_manifest.json` | `e3df72c` | settings, versions, swap and load average of the probe run |
| `STOP.md` | `fd183c2` | why the full run was not launched and what would reopen it |

The tests are `test_workflow_authoring.py` in the repository root. They import no torch, call no model and run no `claude` command. The tests at the end of the file check this folder's write-up: the model id, the numbers and the commit hashes in the table above.

## Free-model runtime baseline (`docs/openrouter_baseline_plan.md`)

A second runtime baseline: free models served by OpenRouter apply the same policy to the same cases and wordings, in rotation, because the 1.7B model above is a weak opponent. The files below belong to that plan. They are not in the table above because the table lists the commit of each file, and these have none yet. Their tests are `test_openrouter_baseline.py` in the repository root; they use a fake transport and send nothing.

| File | What it is |
|---|---|
| `openrouter_client.py` | lists the free text models, rotates over them by case, retries an empty reply once, benches a model after 3 failed calls in a row, spaces requests 3.5 s apart, counts the day's requests in the log |
| `openrouter_run.py` | the runner: 16 boundary cases and the first 150 random cases from `runtime_baseline.py`, in 3 wordings, 498 pairs; resumable; `--limit N` runs the first N pairs |
| `openrouter_models.json` | the free models listed on the day of the run, the router left out and why, and the lists it replaced |
| `openrouter_outputs.jsonl` | one line per (case, wording) pair: expected outcome, the model's outcome or a recorded failure, which model answered, how many requests it took |
| `openrouter_log.jsonl` | one line per request: model, status, seconds, tokens, outcome, reason and the last 80 characters of the reply; no header and no key |
| `openrouter.log` | the runner's own progress output from the full run on 2026-11-11: the settings, one line per pair from number 11 on (pairs 1 to 10 came from the probe) with the answering model, the requests, the seconds and the running totals, and a closing summary line |
| `openrouter_analyze.py` | the analysis: per model id, n, accuracy against the policy function with a Wilson 95% interval, agreement of the three wordings, boundary-case accuracy, calls, failures, rotations, benched models and tokens per 1,000 decisions; the pool marked as a pool of different models; exit 2 when fewer than 498 pairs are complete; fills the generated block of `data/results/RESULTS_workflow_authoring.md` |
| `openrouter_results.json` | what `openrouter_analyze.py` computed, from `openrouter_outputs.jsonl`, `openrouter_log.jsonl` and `openrouter_models.json`; the numbers in the RESULTS block are this file's own text |
| `openrouter_probe1_outputs.jsonl`, `openrouter_probe1_log.jsonl` | the first 10-pair probe, run with 16 and 256 tokens: it took 50 requests, and 3 of 10 pairs failed with 6 requests each (two of the four models asked ran out of tokens while reasoning, and two returned 429). The budgets were raised and these files were set aside as evidence. They are not part of the baseline |

Run, from the repository root: `.venv/bin/python data/results/25_workflow_authoring/openrouter_run.py --limit 10` for a probe, and `--daily-limit 1000` for the full run (the default of 50 is for an account under 10 credits). The key is read from `.env` by parsing the file and is never printed. If it is missing the script stops naming `.env` and sends nothing.

## How to run each step

Run every command from the repository root with the project's virtual environment.

1. **Tests.** `.venv/bin/python -m pytest -q test_workflow_authoring.py`. No other step is needed first.
2. **Exhaustive check.** `.venv/bin/python data/results/25_workflow_authoring/evaluate_flow.py`. It reads `flow_final.json`, never changes it, and rewrites `flow_results.json` with the same bytes. It exits 0 when the mutation check changed a state, 1 when it did not (the comparison is then not shown able to fail), and 2 when a file cannot be read or written.
3. **Authoring.** `.venv/bin/python data/results/25_workflow_authoring/author.py --policy small` needs the `claude` command on the path. Today it stops at once with exit code 13 and makes no call, because `flow_final.json` exists. The log holds 1 of the 8 calls allowed.
4. **Runtime probe.** `.venv/bin/python data/results/25_workflow_authoring/runtime_baseline.py --limit 3` needs the Hugging Face cache folder `models--Qwen--Qwen3-1.7B` and about 8 GB of free memory, because the model runs in float32. It took about 7 minutes on 2026-11-11. It appends 9 lines to `runtime_outputs.jsonl`, which was deleted after `probe_summary.py` copied them into `runtime_probe.json`, so run `probe_summary.py` right after it. Do not run two torch jobs at once, and read `sysctl vm.swapusage` first: above 95% swap the script waits up to 30 minutes. This step was not repeated when this file was written.
5. **Full runtime baseline.** Not run. Its launch line is in task 2.2 of the plan, and it needs a decision from the author first (see `STOP.md`).

To re-measure two numbers that no result file stores (the development-set counts of the mutation table and the interpreter's time per 1000 decisions), run this from the repository root:

```
.venv/bin/python - <<'EOF'
import random, sys, time
sys.path.insert(0, "data/results/25_workflow_authoring")
import flow
frozen = flow.load_flow("data/results/25_workflow_authoring/flow_final.json")
dev = random.Random(11).sample(flow.DOMAIN, 500)
for node in ("d14", "d2"):
    for delta in (-1, 1):
        copy = flow.mutate_threshold(frozen, node, delta)
        print(node, delta, "development:", flow.compare(copy, dev)["disagreements"],
              "all states:", flow.compare(copy, flow.DOMAIN)["disagreements"])
start = time.perf_counter()
for _ in range(20):
    for state in flow.DOMAIN:
        flow.run(frozen, state)
seconds = time.perf_counter() - start
print(f"{seconds / (20 * len(flow.DOMAIN)) * 1000:.4f} s per 1000 decisions")
EOF
```

It printed 0 and 1, 1 and 1, 0 and 2, 0 and 2 (development and all states) for the four moves, and 0.0135 s to 0.0205 s per 1000 decisions over four runs on 2026-11-11 (the last run printed 0.0135 s), with the machine at load average 27.

## Where the run departed from the plan and the protocol

No rule of `protocol.md` turned out to be wrong, so none was edited. These are the departures and surprises:

* **The runtime baseline was stopped by the plan's own rule.** The plan stops the run when the projection is above 240 minutes. The probe measured 44.332 s per generation, so the 1548 generations would need 1143.8 minutes. Tasks 2.3 and 3.1 are marked `[~]` for that reason.
* **The plan's line citation was corrected.** Task 2.1 said "about line 775" of `05_langgraph_cascade.ipynb`; line 775 is exactly the `from_pretrained` call, in cell 33.
* **A provenance line was shown to the model.** `policy_small.md` contains "The rule names are copied from `07_policy_check.ipynb`". The protocol fixes that file, so it was left as it is. With tools disabled the line cannot lead the model to the notebook, and the authoring log shows no tool use.
* **The development set cannot see a boundary error.** Moving the 14-day line by 1 changes 0 or 1 of the 500 development states and 1 of the 2928 in all. A flow can pass the revision loop with an off-by-one error, and only the check on every state finds it. This is why the plan checks every state.
* **The probe replies cannot be read as accuracy.** All 9 were `full`, from 3 cases at one day count.

## Not done

The 1548 generations never ran, so no interval, McNemar test or wording-agreement figure exists, and no other authoring model was tried. There is no result for the 49-rule policy. The results summary lists what that leaves open.
