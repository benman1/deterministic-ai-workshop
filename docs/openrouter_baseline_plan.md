# Runtime baseline on free OpenRouter models, with rotation

Extends `docs/workflow_authoring_plan.md`. That plan's runtime baseline is a local 1.7-billion-parameter model, which makes the comparison with the authored flow close to foregone. This plan adds larger models that OpenRouter serves at zero price, applied to the same cases and the same wordings. Runs after `docs/workflow_authoring_plan.md` in the queue. `OPENROUTER_API_KEY` is in `~/deterministic-ai-workshop/.env` (gitignored, checked 2026-11-09; the account is not on the free tier, so the 1,000 requests per day limit applies). The client reads the key from that file itself, parsing lines with Python, never with `source`, `cat`, `env` or `printenv`, and never writes it anywhere.

## Expected benefits
1. The book can say how larger models applying the policy at runtime compare with the authored flow on accuracy and on agreement across wordings, instead of only a 1.7B model.
   Signal: `data/results/25_workflow_authoring/openrouter_results.json` holds accuracy with a Wilson interval and the three-wordings agreement rate per model, with n per model.
2. The book states what free-tier models cost to depend on: how often a call failed and the run had to rotate.
   Signal: the same file holds failures, rotations, and the model ids actually returned.

## Critical path
1. Client with rotation and tests (no network). 2. Listing and a 10-call probe. 3. Full run. 4. Analysis.

Start first: task 1.1.

## Constraints
- In scope: new files in `data/results/25_workflow_authoring/` named `openrouter_*`, tests in `test_openrouter_baseline.py`, an appended section in `data/results/RESULTS_workflow_authoring.md`.
- Out of scope: the authoring calls (they stay on `claude-sonnet-5-5`), `gate.py`, `meridian.py`, notebooks.
- Never do: print, log or commit the key, the `Authorization` header or the environment; send any evaluation case that contains personal data (the cases are synthetic states, so this is satisfied; the prompt holds the policy prose and one rendered case only); run a process by command line match (`pgrep -f`); use `git add -A`.
- Rate limits (OpenRouter documentation, https://openrouter.ai/docs/api-reference/limits, read 2026-11-09): free models allow 20 requests per minute, and 50 requests per day for an account with under 10 credits purchased, 1,000 per day with at least 10. The limits are per account, so rotating models does not raise them. The client (`openrouter_client.py`, which the runner uses) reads the daily count from the request log, spaces requests at least 3.5 s apart, and raises `DailyLimitReached` when the day's budget (50 or 1,000, set by the runner's `--daily-limit`, default 50) is used; the runner stops with a message. It resumes the next day by skipping completed pairs.
- Libraries: `urllib` or `requests` only if already in `.venv`; do not install packages.

## Phase 1: Client, listing, probe
Serves: benefits 1, 2
- [x] 1.1 Write `openrouter_client.py`: `list_free_models()` calls `https://openrouter.ai/api/v1/models` (no key needed), keeps text-output models whose prompt and completion prices are both 0, whose id is not an image, audio or music model (`architecture.output_modalities` equals `["text"]`), and whose context length is at least 8,000; sorts by id for a stable order. `complete(prompt)` takes the next model round-robin by case index, sends a chat completion with temperature 0 and `max_tokens` 16 (reasoning models: if the reply is empty, retry once with `max_tokens` 256 and read the last word of the content), and on HTTP 429, 5xx, timeout (30 s) or an empty or unparseable reply moves to the next model, at most 4 models per call. A model that fails 3 calls in a row is benched for the rest of the run. Every attempt is appended to `openrouter_log.jsonl`: requested id, returned `model` field, status, seconds, usage tokens, the parsed outcome, and no headers. Tests use a fake transport (no network) and cover rotation on 429, benching, the empty-reply retry, and that the log lines contain no key string.
  Acceptance: `.venv/bin/python -m pytest -q test_openrouter_baseline.py` passes, and the test that greps the log for the key's value passes.
  Files: data/results/25_workflow_authoring/openrouter_client.py, test_openrouter_baseline.py
  Done 2026-11-11: 62 tests pass, 1 skips (`test_the_real_log_and_key_on_this_machine_do_not_overlap` skips until task 1.2 creates `openrouter_log.jsonl`, then it greps the real log for the real key). `test_log_lines_contain_no_key_header_or_environment` greps the fake-key log and passes. Three mutations (key scrub off, benching off, retry limit 16) each failed the tests that name them. Live `list_free_models()` returned 13 ids, matching an independent count (15 free entries minus 2 audio-output Lyria models). Corrections made against the code: (a) the tests are in the repo root `test_openrouter_baseline.py`, next to `test_workflow_authoring.py`; (b) the client, not the runner, enforces the 3.5 s spacing and the daily limit, because retries and moves to the next model are requests too (`OpenRouterClient(..., daily_limit=N)`; it counts today's UTC lines in `openrouter_log.jsonl` and raises `DailyLimitReached` before sending), so task 1.2's runner only passes `--daily-limit` through and catches that exception; (c) `complete(prompt, case_index, label)` returns a result with `outcome` None after 4 failed models (a recorded failure), and raises `AuthError` on HTTP 401, `AllModelsBenched` when no model is left; (d) the live list includes `openrouter/free`, OpenRouter's router across free models: its `returned` field will name varying models, so the analysis groups by returned id as task 2.1 says. Look at the models file in task 1.2 and decide then whether to drop it.
- [ ] 1.2 Write `openrouter_run.py` using the same cases, wordings and parser as `runtime_baseline.py` (import them; do not copy), 16 boundary cases plus the first 150 of the 500 random cases, 3 wordings, 498 calls. Write the model list and date to `openrouter_models.json` first. Run `--limit 10` in the foreground and read all 10 replies and `openrouter_log.jsonl`.
  Acceptance: `openrouter_models.json` lists at least 3 models; the 10 probe lines each have an outcome or a recorded failure; no line contains the key.
  Files: data/results/25_workflow_authoring/openrouter_run.py, openrouter_models.json, openrouter_log.jsonl
- [ ] 1.3 Run the full set in a detached session: `screen -dmS or25 bash -lc 'cd ~/deterministic-ai-workshop && exec .venv/bin/python data/results/25_workflow_authoring/openrouter_run.py --daily-limit 1000 >> data/results/25_workflow_authoring/openrouter.log 2>&1'` (use `--daily-limit 50` and stop after day 1 when the account has under 10 credits; then mark this task `[~]` with the date and the count done, because 498 calls need 10 days at 50). Read the first 20 lines of `openrouter_log.jsonl` and the failure rate before leaving it.
  Acceptance: `screen -ls` lists `or25` and the log has at least 20 lines, or the `[~]` note names the daily limit.
  Files: data/results/25_workflow_authoring/openrouter.log

## Phase 2: Analysis
Serves: benefits 1, 2
- [ ] 2.1 Write `openrouter_analyze.py`: per returned model id, n, accuracy against the policy function with a Wilson 95% interval, three-wordings agreement, and the boundary-case accuracy; pooled accuracy marked as a pool of different models; calls, failures, rotations and benched models; tokens per 1,000 decisions. Exit non-zero if fewer than 498 pairs are complete. Append a section to `RESULTS_workflow_authoring.md` with the numbers copied from `openrouter_results.json`, and state that free models change or disappear, that the pool is not one model, that per-model n is small, and that free-tier requests may be logged by providers (the cases are synthetic).
  Acceptance: `openrouter_results.json` exists and five numbers in the appended section match it by grep.
  Files: data/results/25_workflow_authoring/openrouter_analyze.py, openrouter_results.json, data/results/RESULTS_workflow_authoring.md

### Acceptance Criteria
**Happy Path** — Given a key and the free list, When the run completes, Then every (case, wording) pair has an outcome or a recorded failure.
**Edge Cases** — A model that returns prose instead of a word counts as invalid for that model, not as a pool failure.
**Error States** — Missing key: exit with a message naming `.env`, nothing is sent.
**Non-Functional** — At least 3.5 s between calls; the daily count never exceeds `--daily-limit`.

## Open decisions
None. The account is not on the free tier, so `--daily-limit 1000` applies. The key is shared with other work (a spend limit of 200 with 116 used), and the free models add no spend.

## How this reaches users
The appended section of `RESULTS_workflow_authoring.md`; the book's cascades chapter cites the numbers after the author's session folds them in.

## Sequencing — what can ship independently
Phase 1 ships alone. Phase 2 waits for the full run.
