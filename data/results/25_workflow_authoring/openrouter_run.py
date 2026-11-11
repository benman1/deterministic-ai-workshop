"""Run the refund-policy cases on free OpenRouter models, with rotation (docs/openrouter_baseline_plan.md, task 1.2).

    .venv/bin/python data/results/25_workflow_authoring/openrouter_run.py --limit 10                    # a 10-pair probe
    .venv/bin/python data/results/25_workflow_authoring/openrouter_run.py --daily-limit 1000            # the full 498 pairs

The cases, the three wordings, the prompt, the policy text, the reply parser and the expected outcome all come from
`runtime_baseline.py` (imported, not copied), so a free model sees exactly the prompt the local 1.7B model saw. The cases are
the 16 boundary combinations and the first 150 of the 500 random verified states: 166 cases x 3 wordings = 498 pairs, taken
case by case. `--limit N` runs the first N pairs (not N cases).

Order of work: the key is read from `.env` first (if it is missing the script stops naming `.env`, and nothing is sent, not
even the model list request). Then the output file is read for pairs already done. Then the free models are listed and
written to `openrouter_models.json` with the date. Only then does the first chat request go out.

Models: `list_free_models()` from `openrouter_client.py`, minus the routers. `openrouter/free` is OpenRouter's own router over
the free models: each request may be served by a different model, so the three wordings of a case would not share a model and
`requested` would say nothing about who answered. It is left out and written to `dropped` in the models file. The other ids
are used in sorted order, case `i` starting at model `i` modulo the number of models still in play.

Output, one JSON line per (case, wording) pair, appended to `openrouter_outputs.jsonl` and flushed at once:
    case, kind, days, flex, airline, wording   which pair this is (as in `runtime_outputs.jsonl`)
    case_index                                 the case's place among the 166, which decides the model it starts on
    expected                                   the policy function's outcome
    outcome, failed                            full, partial or deny, or null with failed true when 4 models in a row gave
                                               no usable answer (a recorded failure: the pair is done and is not retried)
    requested, returned                        the model that gave the outcome and the `model` field of its answer
    tries, models_tried                        requests the pair took (retries and moves included) and the models asked, in order
    benched                                    models this pair's call put on the bench (their third failed call in a row)
    ts, seconds                                UTC time written; wall seconds for the pair, the 3.5 s pacing included
The per-request facts (status, tokens, reason, the tail of the reply) are in `openrouter_log.jsonl`, written by the client.

Resume: a pair already in the output file is skipped, so a run stopped by the daily limit or by a kill carries on where it
was. A last line cut off by a kill is dropped and its pair is done again. A pair that appears twice, a line that is not JSON
or a record that does not belong to these cases stops the run with the line number. The output file is locked while a run
holds it, so two runs cannot double a pair or break the pacing.

Exit codes: 0 every requested pair is in the output; 1 the run could not start or had to stop (no key, key refused, no free
model, every model benched, damaged file, bad option); 2 the day's request budget is used and pairs remain (run again after
00:00 UTC). Recorded failures do not change the exit code: they are results.

The key is read by `openrouter_client.load_key` from `.env` and handed to the transport. It is never printed, logged or put on
a command line; no environment variable is read or printed.
"""
from __future__ import annotations

import argparse
import fcntl
import http.client
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, NamedTuple, Sequence, TextIO

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import openrouter_client as oc  # noqa: E402
import runtime_baseline as rb  # noqa: E402 - the book's cases, wordings, prompt and parser, not copies

RANDOM_USED = 150  # of the 500 random cases; the 16 boundary cases are all used
OUT_PATH = HERE / "openrouter_outputs.jsonl"
MODELS_PATH = HERE / "openrouter_models.json"
ROUTER_PREFIX = "openrouter/"
ROUTER_REASON = "router: each request may be served by a different model, so no fixed model answers a case"
MIN_MODELS = 3  # below this, say so; rotation needs a few models
EXIT_OK, EXIT_ERROR, EXIT_DAILY_LIMIT = 0, 1, 2
USER_ERRORS = (oc.UserError, rb.UserError)


class Pair(NamedTuple):
    index: int  # the case's place among the 166
    case: rb.Case
    wording: str


# ---- cases and models -------------------------------------------------------------------------

def build_pairs() -> list[Pair]:
    """16 boundary cases and the first 150 random ones, each in the 3 wordings, case by case."""
    cases = rb.build_cases()
    boundary = [c for c in cases if c.kind == "boundary"]
    random_cases = [c for c in cases if c.kind == "random"]
    if len(random_cases) < RANDOM_USED:
        raise rb.UserError(f"runtime_baseline.build_cases() gives {len(random_cases)} random cases, fewer than the {RANDOM_USED} "
                           f"this plan uses")
    chosen = boundary + random_cases[:RANDOM_USED]
    return [Pair(i, c, w) for i, c in enumerate(chosen) for w in rb.WORDING_NAMES]


def choose_models(listed: Sequence[str]) -> tuple[list[str], list[dict]]:
    """(models to use, models left out with the reason). Routers are left out; the order of `listed` is kept."""
    use = [m for m in listed if not m.startswith(ROUTER_PREFIX)]
    dropped = [{"id": m, "reason": ROUTER_REASON} for m in listed if m.startswith(ROUTER_PREFIX)]
    return use, dropped


def write_models_file(path: Path, use: Sequence[str], dropped: Sequence[dict], fetched: datetime) -> dict:
    """Write the list and the date. The list this replaces is kept under `earlier` when it differs. Returns what was written."""
    old = None
    if path.is_file():
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(old, dict) or not isinstance(old.get("models"), list):
                raise ValueError
        except ValueError:
            raise rb.UserError(f"{path.name} is not a model list this script wrote (a JSON object with a `models` list); "
                               f"it is kept as it is, so fix or move it before running again") from None
    earlier = list(old.get("earlier", [])) if old else []
    if old and old["models"] != list(use):
        earlier.append({k: old.get(k) for k in ("date", "fetched_utc", "count", "models", "dropped")})
    doc = {"source": oc.MODELS_URL, "date": fetched.strftime("%Y-%m-%d"), "fetched_utc": fetched.strftime("%Y-%m-%dT%H:%M:%SZ"),
           "count": len(use), "models": list(use), "dropped": list(dropped), "earlier": earlier}
    rb.write_manifest(path, doc)  # a temporary file, then a rename: a kill never leaves half a file
    return doc


def fetch_free_models(fetch: Callable[[], object] | None) -> list[str]:
    try:
        return oc.list_free_models(fetch)
    except (OSError, http.client.HTTPException, ValueError) as e:
        raise rb.UserError(f"cannot get the free model list from {oc.MODELS_URL}: {type(e).__name__}: {rb.one_line(e)}. "
                           f"Nothing was sent to a model.") from None


# ---- the loop ---------------------------------------------------------------------------------

def run_pairs(client: oc.OpenRouterClient, todo: Sequence[Pair], policy: str, sink: TextIO, log: TextIO, stats: dict, *,
              first_number: int, total: int, clock: Callable[[], float]) -> None:
    """Ask for each pair, write a JSON line and a log line as each finishes. `stats` counts as it goes."""
    for i, pair in enumerate(todo):
        case, wording = pair.case, pair.wording
        number = first_number + i
        prompt = rb.build_prompt(policy, case, wording)
        benched_before = len(client.benched)
        t0 = clock()
        done = client.complete(prompt, pair.index, label=f"{case.id}/{wording}")
        seconds = clock() - t0
        want = rb.expected(case)
        newly_benched = client.benched[benched_before:]
        rec = {"case": case.id, "kind": case.kind, "days": case.days, "flex": case.flex, "airline": case.airline,
               "wording": wording, "case_index": pair.index, "expected": want, "outcome": done.outcome,
               "failed": done.outcome is None, "requested": done.requested, "returned": done.returned, "tries": done.tries,
               "models_tried": list(done.models_tried), "benched": list(newly_benched), "ts": rb.now_utc(),
               "seconds": round(seconds, 3)}
        sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
        sink.flush()
        stats["written"] += 1
        stats["requests"] += done.tries
        stats["rotations"] += len(done.models_tried) - 1
        stats["benched"].extend(newly_benched)
        if done.outcome is None:
            stats["failed"] += 1
            shown = f"FAILED, no usable answer from {len(done.models_tried)} models ({', '.join(done.models_tried)})"
        else:
            stats["correct"] += done.outcome == want
            verdict = "ok" if done.outcome == want else "WRONG"
            shown = f"{done.outcome} (expected {want}, {verdict}) from {done.returned or done.requested}"
        bench = f"; benched {', '.join(newly_benched)}" if newly_benched else ""
        rb.emit(log, f"[{number}/{total}] {case.id} {wording} -> {shown}; {done.tries} request{'s' if done.tries != 1 else ''}, "
                     f"{seconds:.1f} s{bench} | so far {stats['correct']} ok, {stats['written'] - stats['correct'] - stats['failed']} "
                     f"wrong, {stats['failed']} failed | requests today {client.sent_today}")


def run(args: argparse.Namespace, *, fetch, transport_factory, key_loader, clock, sleep, now, log: TextIO) -> int:
    if args.limit is not None and args.limit < 1:
        raise rb.UserError(f"--limit must be a whole number of 1 or more, got {args.limit}")
    if args.daily_limit < 1:
        raise rb.UserError(f"--daily-limit must be a whole number of 1 or more, got {args.daily_limit}")
    out, models_path = Path(args.out), Path(args.models_file)
    pairs = build_pairs()
    scope = pairs[: args.limit] if args.limit else pairs
    all_cases = list({p.case.id: p.case for p in pairs}.values())  # a file from a longer run is not damage
    try:
        policy = rb.POLICY_PATH.read_text(encoding="utf-8")
    except OSError as e:
        raise rb.UserError(f"cannot read the policy {rb.POLICY_PATH}: {e.strerror}") from None
    key = key_loader(Path(args.env))  # raises, naming .env, when the key is missing: nothing has been sent yet
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as sink:
        try:
            fcntl.flock(sink, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise rb.UserError(f"another run holds {out}; one run at a time writes to a file, so wait for it or stop it") from None
        torn = rb.repair_torn_tail(out)
        if torn:
            rb.emit(log, f"{out.name}: {'dropped a torn last line (no newline, not JSON); its pair is done again' if torn == 'dropped' else 'added the missing newline to a complete last line'}")
        done_pairs = rb.read_done(out, all_cases)
        todo = [p for p in scope if (p.case.id, p.wording) not in done_pairs]
        before = len(scope) - len(todo)
        rb.emit(log, f"openrouter_run: {len(scope)} pairs of {len(pairs)} ({len(all_cases)} cases x {len(rb.WORDING_NAMES)} wordings); "
                     f"already done: {before}; to do: {len(todo)}; daily limit {args.daily_limit}")
        if not todo:
            rb.emit(log, f"nothing to do: every selected (case, wording) pair is already in {out.name}")
            return EXIT_OK
        use, dropped = choose_models(fetch_free_models(fetch))
        if not use:
            raise rb.UserError(f"{oc.MODELS_URL} lists no free text model that is not a router right now. Nothing was sent to a model.")
        doc = write_models_file(models_path, use, dropped, now())
        rb.emit(log, f"{doc['count']} free models on {doc['date']} (written to {models_path.name}): {', '.join(use)}")
        for d in dropped:
            rb.emit(log, f"left out {d['id']}: {d['reason']}")
        if len(use) < MIN_MODELS:
            rb.emit(log, f"warning: only {len(use)} free models; the plan wants at least {MIN_MODELS} for rotation to mean something")
        client = oc.OpenRouterClient(use, transport_factory(key), daily_limit=args.daily_limit, log_path=Path(args.log),
                                     secret=key, clock=clock, sleep=sleep, now=now)
        rb.emit(log, f"requests already logged for today (UTC): {client.sent_today} of {args.daily_limit}")
        stats = {"written": 0, "failed": 0, "correct": 0, "requests": 0, "rotations": 0, "benched": []}
        code = EXIT_OK
        try:
            run_pairs(client, todo, policy, sink, log, stats, first_number=before + 1, total=len(scope), clock=clock)
        except oc.DailyLimitReached as e:
            code = EXIT_DAILY_LIMIT
            rb.emit(log, f"daily limit reached: {e}. {before + stats['written']} of {len(scope)} pairs are in {out.name}; "
                         f"run again after 00:00 UTC to carry on")
        except oc.AllModelsBenched as e:
            raise rb.UserError(f"{e}; stopping. {before + stats['written']} of {len(scope)} pairs are in {out.name}; run again "
                               f"to bench nothing and try every model afresh") from None
        wrong = stats["written"] - stats["correct"] - stats["failed"]
        rb.emit(log, f"{'done' if code == EXIT_OK else 'stopped'}: written {stats['written']}, matching the policy "
                     f"{stats['correct']}, wrong {wrong}, failed {stats['failed']}; {stats['requests']} requests, "
                     f"{stats['rotations']} moves to another model; benched: {', '.join(stats['benched']) or 'none'}")
        return code


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="openrouter_run.py", description=(
        "Ask free OpenRouter models, in rotation, to apply the Meridian refund policy to 166 cases in 3 wordings "
        "(498 pairs), and write one JSON line per pair."))
    p.add_argument("--limit", type=int, default=None, help="run only the first N pairs; default all 498")
    p.add_argument("--daily-limit", type=int, default=50, help="most requests to send per UTC day, counted from the log; "
                   "default 50 (an account under 10 credits); use 1000 for an account with at least 10 credits")
    p.add_argument("--out", default=str(OUT_PATH), help=f"JSONL file to append to; default {OUT_PATH.name} next to this script")
    p.add_argument("--models-file", default=str(MODELS_PATH), help=f"where to write the model list; default {MODELS_PATH.name}")
    p.add_argument("--log", default=str(oc.LOG_PATH), help=f"the client's request log; default {oc.LOG_PATH.name}")
    p.add_argument("--env", default=str(oc.ENV_PATH), help="env file holding OPENROUTER_API_KEY; default .env at the repository root")
    return p


def main(argv: list[str] | None = None, *, fetch: Callable[[], object] | None = None, transport_factory=oc.make_transport,
         key_loader=oc.load_key, clock=time.monotonic, sleep=time.sleep, now: Callable[[], datetime] | None = None,
         log: TextIO | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run(args, fetch=fetch, transport_factory=transport_factory, key_loader=key_loader, clock=clock, sleep=sleep,
                   now=now or (lambda: datetime.now(timezone.utc)), log=log or sys.stdout)
    except USER_ERRORS as e:
        print(f"error: {e}", file=sys.stderr, flush=True)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
