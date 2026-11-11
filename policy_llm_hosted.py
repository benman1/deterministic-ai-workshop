"""Hosted free models on OpenRouter answer the refund cases, one JSON line per (model, case)
(`docs/policy_llm_plan.md`, task 3.2, float).

The same cases, the same prompt and the same reading of a reply as the Qwen runs of `policy_llm_run.py`: the files are
`cases.jsonl` and `prompt.txt`, checked against `cases.meta.json` before anything is sent, and a reply is read by
`policy_llm_run.parse_outcome` (the first of the whole words full, partial or deny). The models are the ones in
`data/results/25_workflow_authoring/openrouter_models.json` (the list `docs/openrouter_baseline_plan.md` used); the file is read,
never written. The client, the key handling, the 3.5 s pacing and the daily budget are `openrouter_client.py`'s.

    .venv/bin/python policy_llm_hosted.py --n 2 --daily-limit 1000                    # a probe: 2 cases on every model
    .venv/bin/python policy_llm_hosted.py --start 0 --end 150 --daily-limit 950       # the 150 cases of task 3.1

How it differs from the Qwen runs, and why
    A fixed model per row. `openrouter_run.py` rotates a case over models; here each model is asked each case itself, so
    `system` is the model id and n is counted per model. No move to another model on failure.
    Case by case. The loop is: for each case, for each model that is not benched. A stop (the daily limit) leaves every model
    on the same cases, give or take the one in flight.
    One request per case, and one more when the text comes back empty. A reasoning model can spend `max_tokens` thinking and
    return nothing (1,024 tokens first, then 2,048, as `openrouter_client.py` does). The Qwen runs allow 32 new tokens with
    thinking off; the hosted models think, so the two are not the same task budget, and the report says so.
    Resume is always on. The results file already holds the Qwen rows, so there is no `--resume` flag: a (model, case) pair
    that is in the file is skipped, and a row made with another prompt stops the run.

What is a row and what is a failure
    A row is written when the service answered with HTTP 200 and a text. If the text has no outcome word (an empty text after the
    retry, or prose), the row has `parsed` null and `correct` false: that is the model's error of kind "no outcome", as for
    Qwen. When the service did not answer (429, 403, 5xx, timeout, a provider error inside a 200), no row is written, because
    that is not an answer; the pair stays to do. A model whose last 3 calls all failed this way is benched for the rest of the
    run and listed as skipped with the reason. One answer clears the count. The run stops, exit 1, when every model is benched.

The output, one JSON object per line, appended to `policy_llm_results.jsonl` next to the Qwen rows
    system, model    the OpenRouter id asked; `model` is the id the answer reported (the two have not differed)
    provider         "openrouter" (this is how the other scripts tell a hosted row from a Qwen row)
    case_id, reply, parsed, plain, correct, seconds, prompt_sha256   as in `policy_llm_run.py`; `reply` is the text with a think
                     block removed and the key, if the model repeated it, replaced by [removed]
    completion_tokens, prompt_tokens   from the answer's `usage`; the completion count includes hidden reasoning
    max_tokens, requests   the budget of the request that gave the answer, and how many requests the pair took (1 or 2)
    hit_token_limit  true when the completion used the whole budget of that request (the hosted meaning of "cut")
    ts               UTC time written

Side files
    `policy_llm_hosted_log.jsonl`   one line per request from the client (status, seconds, tokens, reason, the tail of the reply)
    `policy_llm_hosted_models.json` every model of the list with n, right, state (ran, skipped, not reached) and the reason a
                     model was benched; rebuilt from the results file at the end of each run, so it is the n per model on disk.
                     A reason stays until the model answers again, so a run that sends nothing leaves the file as it was

The daily budget is the account's, not this script's. Requests today are counted from this script's log and from
`openrouter_log.jsonl` and `openrouter_probe1_log.jsonl`, the earlier study's logs, so a day shared with it is not double
spent. Exit codes: 0 every selected pair is in the file; 1 the run could not start or had to stop; 2 the budget is used and pairs
remain (run again after 00:00 UTC).

The key is read by `openrouter_client.load_key` from `.env`, by parsing lines. It is never printed, logged or put on a command line.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, NamedTuple, Sequence, TextIO

ROOT = Path(__file__).resolve().parent
OR_DIR = ROOT / "data" / "results" / "25_workflow_authoring"
sys.path.append(str(OR_DIR))
import openrouter_client as oc  # noqa: E402 - the client, the key reader and the pacing; not copied
import policy_llm_run as pr  # noqa: E402 - the cases, the prompt checks and the parser of the Qwen runs
from ncm_generate import UserError, emit, one_line  # noqa: E402
from qwen_generate import clean_summary  # noqa: E402

CASE_DIR = pr.CASE_DIR
PROVIDER = "openrouter"
DEFAULT_MODELS = OR_DIR / "openrouter_models.json"
DEFAULT_LOG = CASE_DIR / "policy_llm_hosted_log.jsonl"
DEFAULT_STATUS = CASE_DIR / "policy_llm_hosted_models.json"
EARLIER_LOGS = (OR_DIR / "openrouter_log.jsonl", OR_DIR / "openrouter_probe1_log.jsonl")
EXIT_OK, EXIT_ERROR, EXIT_DAILY_LIMIT = 0, 1, 2


class Answer(NamedTuple):
    ok: bool                    # the service answered with HTTP 200 and a text (the text may hold no outcome)
    reply: str                  # the text, cleaned; "" when there is none
    parsed: str | None
    returned: str | None
    requests: int
    max_tokens: int
    prompt_tokens: object
    completion_tokens: object
    seconds: float
    status: int
    reason: str                 # ok, empty, no_outcome, rate_limited, server_error, http_error, provider_error, timeout, network
    error: str | None


def count_day_lines(path: Path, day: str) -> int:
    """Request lines of `day` (YYYY-MM-DD, UTC) in a client log. A missing file is 0; a line that is not JSON is skipped."""
    if not path.is_file():
        return 0
    count = 0
    with path.open(encoding="utf-8") as log:
        for line in log:
            try:
                ts = json.loads(line).get("ts")
            except (ValueError, AttributeError):
                continue
            count += isinstance(ts, str) and ts.startswith(day)
    return count


class HostedClient(oc.OpenRouterClient):
    """The OpenRouter client, asking one named model and reading the reply with the policy study's rule."""

    def __init__(self, *args, earlier_logs: Sequence[Path] = (), **kwargs):
        self.earlier_logs = tuple(Path(p) for p in earlier_logs)  # set first: the parent counts the day's lines on creation
        super().__init__(*args, **kwargs)

    def _count_log(self, day: str) -> int:
        return super()._count_log(day) + sum(count_day_lines(p, day) for p in self.earlier_logs)

    def ask(self, model: str, prompt: str, case_id: int) -> Answer:
        """One (model, case): the request, one retry with a larger budget for an empty text, the reading. Every request is logged."""
        self.calls += 1
        self._tries = 0
        base = {"label": f"policy case {case_id}", "case_index": case_id, "call": self.calls}
        started = self.clock()
        max_tokens = oc.MAX_TOKENS
        sent = self._send(model, prompt, max_tokens)
        if sent.reason == "ok" and not sent.text.strip():  # a reasoning model that used its tokens thinking
            self._log(sent, base, model, max_tokens, None, "empty")
            max_tokens = oc.RETRY_MAX_TOKENS
            sent = self._send(model, prompt, max_tokens)
        reply, parsed, reason = "", None, sent.reason
        if sent.reason == "ok":
            text = sent.text.replace(self.secret, "[removed]") if self.secret else sent.text
            reply = clean_summary(text)
            parsed = pr.parse_outcome(reply)
            reason = "ok" if parsed else ("no_outcome" if reply else "empty")
        self._log(sent, base, model, max_tokens, parsed, reason)
        if sent.status == 401:
            raise oc.AuthError(f"OpenRouter refused the key (HTTP 401): check {oc.KEY_NAME} in {oc.ENV_PATH.name}. Nothing more was sent.")
        if oc._is_daily_limit(sent):
            raise oc.DailyLimitReached(f"OpenRouter says the daily limit is used: {sent.error}")
        return Answer(sent.reason == "ok", reply, parsed, sent.returned, self._tries, max_tokens, sent.prompt_tokens,
                      sent.completion_tokens, round(self.clock() - started, 3), sent.status, reason, sent.error)


# ---- inputs ------------------------------------------------------------------------------------

def read_models(path: Path) -> list[str]:
    """Ids from the `models` list of a models file (the one `openrouter_run.py` wrote), in order, without repeats."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except OSError:
        raise UserError(f"models file not found: {path}") from None
    except ValueError:
        raise UserError(f"{path.name} is not JSON") from None
    models = doc.get("models") if isinstance(doc, dict) else None
    if not (isinstance(models, list) and models and all(isinstance(m, str) and m for m in models)):
        raise UserError(f"{path.name} has no `models` list of model ids")
    return list(dict.fromkeys(models))


def hosted_rows(path: Path) -> list[dict]:
    """The hosted rows of a results file. A line that is not a JSON object is an error naming the line."""
    rows: list[dict] = []
    if not path.is_file():
        return rows
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            raise UserError(f"{path} line {n} is not JSON; fix or remove it") from None
        if isinstance(row, dict) and row.get("provider") == PROVIDER:
            rows.append(row)
    return rows


# ---- the status file ---------------------------------------------------------------------------

def build_status(models: Sequence[str], rows: Sequence[dict], skipped: dict[str, str], earlier: dict[str, str], answered_now: set[str],
                 day: str, daily_limit: int) -> dict:
    """Per model: n and right from the rows on disk. State `ran` when the model has rows, `skipped` when it has none and a
    reason is known, else `not reached`. A reason is this run's bench note, else the note an earlier run left, kept until the
    model answers again (`answered_now`), so a run that sends nothing does not rewrite the file."""
    out: dict[str, dict] = {}
    for m in models:
        mine = [r for r in rows if r.get("system") == m]
        kept = None if m in answered_now else earlier.get(m)
        reason = skipped.get(m) or kept
        state = "ran" if mine else ("skipped" if reason else "not reached")
        out[m] = {"n": len(mine), "right": sum(1 for r in mine if r.get("correct") is True), "state": state, "reason": reason}
    return {"date": day, "daily_limit": daily_limit, "models": out}


def write_json_atomic(path: Path, doc: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_earlier_reasons(path: Path) -> dict[str, str]:
    """The reason each model carried in the status file an earlier run wrote. A missing or unreadable file is no reasons."""
    try:
        models = json.loads(path.read_text(encoding="utf-8"))["models"]
        return {m: v["reason"] for m, v in models.items() if isinstance(v.get("reason"), str) and v["reason"]}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


# ---- the loop ----------------------------------------------------------------------------------

def failure_text(model: str, answer: Answer, streak: int) -> str:
    detail = f": {one_line(answer.error, 120)}" if answer.error else ""
    return f"benched after {streak} failed calls in a row; last was HTTP {answer.status} ({answer.reason}){detail}"


def run_pairs(client: HostedClient, models: Sequence[str], cases: Sequence[dict], template: str, done: set[tuple[str, int]],
              sink: TextIO, log: TextIO, stats: dict, *, clock: Callable[[], float]) -> None:
    """Case by case, model by model. `stats` counts as it goes; a model's failures in a row are in stats['streak']."""
    total = sum(1 for c in cases for m in models if (m, c["id"]) not in done)
    for case in cases:
        prompt = pr.fill_prompt(template, case["case_text"])
        digest = pr.prompt_hash(prompt)
        facts = f"days {case['days']}, {'flex' if case['flex'] else 'standard'}, {'airline' if case['airline'] else 'customer'}"
        for model in models:
            if model in stats["skipped"] or (model, case["id"]) in done:
                continue
            answer = client.ask(model, prompt, case["id"])
            stats["pairs"] += 1
            stats["requests"] += answer.requests
            head = f"[{stats['pairs']}/{total}] case {case['id']} ({facts}) {model}"
            if not answer.ok:
                streak = stats["streak"][model] = stats["streak"].get(model, 0) + 1
                stats["failed"][model] = stats["failed"].get(model, 0) + 1
                tail = ""
                if streak >= oc.BENCH_AFTER:
                    stats["skipped"][model] = failure_text(model, answer, streak)
                    tail = f"; {stats['skipped'][model]}"
                emit(log, f"{head}: FAILED, HTTP {answer.status} ({answer.reason}) {one_line(answer.error or '', 100)}; "
                          f"{answer.requests} request{'s' if answer.requests != 1 else ''}, {answer.seconds:.1f} s{tail} "
                          f"| requests today {client.sent_today}")
                continue
            stats["streak"][model] = 0
            used = answer.completion_tokens
            rec = {"system": model, "provider": PROVIDER, "model": answer.returned or model, "case_id": case["id"],
                   "reply": answer.reply, "parsed": answer.parsed, "plain": case["plain"],
                   "correct": answer.parsed == case["plain"], "completion_tokens": used,
                   "prompt_tokens": answer.prompt_tokens, "max_tokens": answer.max_tokens, "requests": answer.requests,
                   "hit_token_limit": isinstance(used, int) and not isinstance(used, bool) and used >= answer.max_tokens,
                   "seconds": answer.seconds, "prompt_sha256": digest,
                   "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
            sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
            sink.flush()
            mine = stats["rows"][model] = stats["rows"].get(model, 0) + 1
            right = stats["right"][model] = stats["right"].get(model, 0) + rec["correct"]
            verdict = "right" if rec["correct"] else ("WRONG (no outcome)" if answer.parsed is None else "WRONG")
            cut = "+" if rec["hit_token_limit"] else ""
            emit(log, f"{head}: reply {one_line(answer.reply) or '(empty)'!r} -> {answer.parsed or 'no outcome'}, plain "
                      f"{case['plain']}, {verdict}; {used}{cut} tokens, {answer.requests} request"
                      f"{'s' if answer.requests != 1 else ''}, {answer.seconds:.1f} s; {right}/{mine} right so far "
                      f"| requests today {client.sent_today}")


def report(models: Sequence[str], rows: Sequence[dict], stats: dict, log: TextIO) -> None:
    for m in models:
        mine = [r for r in rows if r["system"] == m]
        new = stats["rows"].get(m, 0)
        right = sum(1 for r in mine if r["correct"])
        emit(log, f"{m}: rows written {new} (in the file: {len(mine)}), right {right} of {len(mine)}, "
                  f"no outcome {sum(1 for r in mine if r['parsed'] is None)}, failed calls {stats['failed'].get(m, 0)}"
                  + (f"; SKIPPED: {stats['skipped'][m]}" if m in stats["skipped"] else ""))


def run(args: argparse.Namespace, *, transport_factory, key_loader, clock, sleep, now, min_interval, log: TextIO) -> int:
    if args.end is not None and args.n is not None:
        raise UserError("give --end or --n, not both")
    if args.daily_limit < 1:
        raise UserError(f"--daily-limit must be a whole number of 1 or more, got {args.daily_limit}")
    out, status_path = Path(args.out), Path(args.status)
    template, all_rows = pr.read_cases(Path(args.cases), Path(args.prompt), Path(args.meta))
    cases = pr.select_cases(all_rows, args.start, args.end if args.n is None else args.start + args.n)
    listed = read_models(Path(args.models_file))
    models = listed
    if args.model:
        unknown = [m for m in args.model if m not in listed]
        if unknown:
            raise UserError(f"model(s) not in {Path(args.models_file).name}: {', '.join(unknown)}")
        models = [m for m in listed if m in args.model]
    key = key_loader(Path(args.env))  # raises, naming .env, when the key is missing: nothing has been sent yet
    emit(log, f"policy_llm_hosted: cases {cases[0]['id']}..{cases[-1]['id']} ({len(cases)} of {len(all_rows)}), "
              f"{len(models)} models from {Path(args.models_file).name}; daily limit {args.daily_limit}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as sink:
        try:
            fcntl.flock(sink, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise UserError(f"another run holds {out}; one run at a time writes to a file, so wait for it or stop it") from None
        done_map = pr.read_done(out)  # a damaged line stops the run here
        wanted = {r["id"]: pr.prompt_hash(pr.fill_prompt(template, r["case_text"])) for r in all_rows}
        stale = sorted(cid for (_, cid), digest in done_map.items() if wanted.get(cid) != digest)
        if stale:
            raise UserError(f"{out} has rows for case(s) {pr._listed(stale)} made with a different prompt than the one in "
                            f"{Path(args.prompt).name}; the prompt is not changed after results exist")
        done = set(done_map)
        todo = sum(1 for c in cases for m in models if (m, c["id"]) not in done)
        emit(log, f"already done: {len(cases) * len(models) - todo}; to do: {todo}")
        earlier = read_earlier_reasons(status_path)
        stats: dict = {"pairs": 0, "requests": 0, "rows": {}, "right": {}, "failed": {}, "streak": {}, "skipped": {}}
        code = EXIT_OK
        if not todo:
            emit(log, "nothing to do: every selected (model, case) pair is already in the output")
        else:
            client = HostedClient(models, transport_factory(key), daily_limit=args.daily_limit, log_path=Path(args.log),
                                  secret=key, clock=clock, sleep=sleep, now=now, min_interval=min_interval,
                                  earlier_logs=[Path(p) for p in (EARLIER_LOGS if args.earlier_log is None else args.earlier_log)])
            emit(log, f"requests already logged for today (UTC), all logs: {client.sent_today} of {args.daily_limit}")
            try:
                run_pairs(client, models, cases, template, done, sink, log, stats, clock=clock)
                if len(stats["skipped"]) == len(models):
                    raise UserError("every model failed 3 calls in a row, so none is left to ask; "
                                    + "; ".join(f"{m}: {r}" for m, r in stats["skipped"].items()))
            except oc.DailyLimitReached as e:
                code = EXIT_DAILY_LIMIT
                emit(log, f"daily limit reached: {e}. Run again after 00:00 UTC to carry on.")
            finally:
                rows = hosted_rows(out)
                write_json_atomic(status_path, build_status(listed, rows, stats["skipped"], earlier,
                                                            {m for m, k in stats["rows"].items() if k},
                                                            now().astimezone(timezone.utc).strftime("%Y-%m-%d"), args.daily_limit))
            report(models, rows, stats, log)
            emit(log, f"{'done' if code == EXIT_OK else 'stopped'}: {stats['pairs']} pairs asked, {stats['requests']} requests; "
                      f"skipped: {', '.join(stats['skipped']) or 'none'}")
    return code


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="policy_llm_hosted.py", description=(
        "Ask each hosted free model on OpenRouter (one fixed model per row, case by case) each refund case and append one JSON "
        "line per (model, case) to the results file, next to the Qwen rows."))
    p.add_argument("--start", type=int, default=0, help="first case id; default 0")
    p.add_argument("--end", type=int, default=None, help="one past the last case id")
    p.add_argument("--n", type=int, default=None, help="number of cases from --start (instead of --end)")
    p.add_argument("--model", action="append", help="OpenRouter id to run; repeat for more than one; default every model in the file")
    p.add_argument("--daily-limit", type=int, default=50, help="most requests to send per UTC day, counted from the logs; default 50 "
                   "(an account under 10 credits); use up to 1000 for an account with at least 10 credits")
    p.add_argument("--cases", default=str(pr.DEFAULT_CASES), help="cases.jsonl from policy_llm_cases.py")
    p.add_argument("--prompt", default=str(pr.DEFAULT_PROMPT), help="prompt.txt from policy_llm_cases.py")
    p.add_argument("--meta", default=str(pr.DEFAULT_META), help="cases.meta.json holding the SHA-256 values of the two files")
    p.add_argument("--models-file", default=str(DEFAULT_MODELS), help="openrouter_models.json from openrouter_run.py (read only)")
    p.add_argument("--out", default=str(pr.DEFAULT_OUT), help=f"results file to append to; default {pr.DEFAULT_OUT.relative_to(ROOT)}")
    p.add_argument("--log", default=str(DEFAULT_LOG), help=f"the client's request log; default {DEFAULT_LOG.name}")
    p.add_argument("--status", default=str(DEFAULT_STATUS), help=f"per-model n and state, rewritten each run; default {DEFAULT_STATUS.name}")
    p.add_argument("--earlier-log", action="append", default=None,
                   help="another client log whose lines of today count against the daily limit; repeat for more than one "
                        "(default: the earlier study's two logs in data/results/25_workflow_authoring/)")
    p.add_argument("--env", default=str(oc.ENV_PATH), help="env file holding OPENROUTER_API_KEY; default .env at the repository root")
    return p


def main(argv: list[str] | None = None, *, transport_factory=oc.make_transport, key_loader=oc.load_key,
         clock=time.monotonic, sleep=time.sleep, now: Callable[[], datetime] | None = None,
         min_interval: float = oc.MIN_INTERVAL, log: TextIO | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run(args, transport_factory=transport_factory, key_loader=key_loader, clock=clock, sleep=sleep,
                   now=now or (lambda: datetime.now(timezone.utc)), min_interval=min_interval, log=log or sys.stdout)
    except (UserError, oc.UserError) as e:
        print(f"error: {e}", file=sys.stderr, flush=True)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
