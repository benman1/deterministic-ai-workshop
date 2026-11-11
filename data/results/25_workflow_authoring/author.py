"""Ask an LLM to write the refund flow, check it, and freeze it (docs/workflow_authoring_plan.md, task 1.3).

    .venv/bin/python data/results/25_workflow_authoring/author.py --policy small

One call is `claude -p --model claude-sonnet-5-5 --output-format json --tools "" --no-session-persistence
--safe-mode`, run in an empty scratch directory outside this repository, with the prompt on standard input. The
Python `anthropic` package and any API key are not used. The reply is parsed for a flow, the flow goes through
the validator (`flow.validate`) and is compared with the policy function on the 500 development states
(`random.Random(11).sample(flow.DOMAIN, 500)`). An attempt passes when the validator accepts the flow and 0
development states differ. A failed attempt becomes a revision prompt that lists the validator message and at
most 10 failing development states, each as its four fields and the policy's outcome, and nothing else about
the other states. At most 3 attempts per policy and at most 8 calls in the log in total: a ninth is refused.

Every call is appended to `author_log.jsonl` (prompt, raw reply, usage, the model id the tool returned). The
first passing flow is frozen as `flow_final.json`; if attempt 3 still fails, the last flow is frozen as it is and
the failure is reported. A flow the model wrote is never edited. The file is created once and never overwritten.
The loop starts by replaying the log, so a run that stopped between attempts carries on with a revision.

Exit codes: 0 frozen and passed; 10 attempts used up (the last flow is frozen if there was one); 11 call budget
used up; 12 invalid run (tool use, more than one turn, a model other than Sonnet 5.5); 13 `flow_final.json`
already exists; 124 a call timed out; 127 the `claude` command is missing; any other non-zero code is the exit
code of `claude`. Nothing is written to `flow_final.json` unless a flow was parsed from a reply.

No torch and no network library is imported. No environment variable or process command line is read or printed.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flow as flowlib  # noqa: E402

MODEL = "claude-sonnet-5-5"
MAX_ATTEMPTS = 3  # per policy: a draft and 2 revisions
MAX_CALLS = 8  # in the log in total, across both policies
DEV_SEED, DEV_SIZE = 11, 500
MAX_SHOWN = 10  # failing development states a revision prompt lists
CALL_TIMEOUT = 900  # seconds
CLAUDE_ARGS = ["claude", "-p", "--model", MODEL, "--output-format", "json", "--tools", "",
               "--no-session-persistence", "--safe-mode"]

LOG_PATH = HERE / "author_log.jsonl"
POLICIES = {"small": {"policy": HERE / "policy_small.md", "out": HERE / "flow_final.json"}}

EXIT_PASSED, EXIT_FAILED, EXIT_BUDGET, EXIT_INVALID, EXIT_FROZEN = 0, 10, 11, 12, 13
EXIT_TIMEOUT, EXIT_MISSING, EXIT_BAD_OUTPUT = 124, 127, 65


class AuthorError(Exception):
    """A reason to stop. `code` is the process exit code."""
    code = 1


class BudgetExhausted(AuthorError):
    code = EXIT_BUDGET


class InvalidRun(AuthorError):
    code = EXIT_INVALID


class AlreadyFrozen(AuthorError):
    code = EXIT_FROZEN


class CallFailed(AuthorError):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code or 1


# ---------------------------------------------------------------- prompts

SCHEMA_TEXT = """\
## Format

A flow is one JSON object with two keys: "start" (the id of the first node) and "nodes" (an object that maps \
each node id to a node). Node ids are strings. Each node has a "type":

- "check_verified": keys "yes" and "no". Go to the node named by "yes" if the customer is verified, otherwise to \
the node named by "no".
- "branch": keys "on", "op", "value", "then" and "else". Compare one field with a constant. Go to the node named \
by "then" if the comparison is true, otherwise to the node named by "else". "on" is "days", "flex" or "airline". \
For "days", "op" is one of "<", "<=", ">", ">=", "==", "!=" and "value" is a whole number. For "flex" and \
"airline", "op" is "==" and "value" is true or false.
- "outcome": key "value", which is "full", "partial" or "deny". The flow stops with that outcome.
- "escalate": no other keys. The flow stops and hands the case to a person.

The program reads whether the customer is verified only in a "check_verified" node.

## What the flow must satisfy

- Every node id named by "start", "yes", "no", "then" or "else" is a key of "nodes".
- Every path from "start" ends in an "outcome" node or an "escalate" node, and no path returns to a node it has \
already visited.
- Every combination of days (a whole number from 0 to 365), flex, airline and verified reaches an "outcome" node \
or an "escalate" node.
- A customer who is not verified never reaches an "outcome" node.
"""


def draft_prompt(policy_text: str) -> str:
    return (
        "Write a decision flow for the refund policy below. A program will run your flow on one booking at a "
        "time and compare its answers with the policy, so the flow must be exact.\n\n"
        f"# Policy\n\n{policy_text.strip()}\n\n# Flow\n\n{SCHEMA_TEXT}\n"
        "Reply with the flow as one JSON object and nothing else.\n"
    )


def _fmt_state(item: dict) -> str:
    s = item["state"]
    return (f"days={s['days']}, flex={str(s['flex']).lower()}, airline={str(s['airline']).lower()}, "
            f"verified={str(s['verified']).lower()}: the policy gives {item['expected']}")


def revision_prompt(policy_text: str, previous_flow: dict | None, check: dict | None, parse_error: str | None) -> str:
    """The prompt for attempt 2 or 3. It shows the validator message and at most MAX_SHOWN failing development states."""
    parts = [
        "You wrote a decision flow for the refund policy below. It did not pass the checks. Write a corrected "
        "flow. A program will run your flow on one booking at a time and compare its answers with the policy, "
        "so the flow must be exact.\n",
        f"# Policy\n\n{policy_text.strip()}\n\n# Flow\n\n{SCHEMA_TEXT}",
        "# What went wrong\n",
    ]
    if parse_error:
        parts.append(f"Your last reply could not be used: {parse_error}\n")
    else:
        parts.append("Your last flow:\n\n```json\n" + json.dumps(previous_flow, indent=2) + "\n```\n")
        errors = (check or {}).get("validator", {}).get("errors", [])
        if errors:
            parts.append("The flow checker reported:\n\n" + "\n".join(f"- {e}" for e in errors) + "\n")
        shown = (check or {}).get("dev", {}).get("first", [])[:MAX_SHOWN]
        if shown:
            parts.append(f"Some bookings got a different outcome from the one the policy gives. Up to {MAX_SHOWN} "
                         "are listed:\n\n" + "\n".join(f"- {_fmt_state(i)}" for i in shown) + "\n")
    parts.append("Reply with the complete corrected flow as one JSON object and nothing else.\n")
    return "\n".join(parts)


# ---------------------------------------------------------------- reading the reply

def extract_flow(reply) -> tuple[dict | None, str | None]:
    """Find the flow in a reply. Returns (flow, None) or (None, why). Text around the JSON is ignored.

    Every top-level JSON object in the reply is a candidate (the search skips past an object it has decoded, so
    the objects nested inside a flow are not candidates). The last candidate that has both "start" and "nodes" is
    the flow, since a final answer comes last. If none has both, the first object is returned and the validator
    names what is missing. No object that parses means a failed attempt.
    """
    if not isinstance(reply, str) or not reply.strip():
        return None, "the reply was empty"
    decoder = json.JSONDecoder()
    found: list[dict] = []
    i = 0
    while True:
        j = reply.find("{", i)
        if j < 0:
            break
        try:
            obj, end = decoder.raw_decode(reply, j)
        except ValueError:
            i = j + 1
            continue
        if isinstance(obj, dict):
            found.append(obj)
        i = end
    shaped = [o for o in found if "start" in o and "nodes" in o]
    if shaped:
        return shaped[-1], None
    if found:
        return found[0], None
    if "{" in reply:
        return None, ("the reply has no JSON object that parses; the flow must be valid JSON (double quotes, "
                      "no trailing commas, no comments)")
    return None, "the reply has no JSON object; reply with the flow as one JSON object"


# ---------------------------------------------------------------- the checks

def dev_states() -> list:
    return random.Random(DEV_SEED).sample(flowlib.DOMAIN, DEV_SIZE)


def check_flow(flow_obj, dev) -> dict:
    """The validator and the development comparison. `passed` needs both clean."""
    report = flowlib.validate(flow_obj)
    cmp = flowlib.compare(flow_obj, dev, limit=MAX_SHOWN)
    return {"validator": report, "dev": cmp, "passed": bool(report["ok"]) and cmp["disagreements"] == 0}


# ---------------------------------------------------------------- the call

def _failed(code: int, message: str) -> dict:
    return {"exit_code": code, "error": message, "reply": None, "model": None, "model_ids": [], "usage": None,
            "model_usage": None, "total_cost_usd": None, "duration_ms": None, "duration_api_ms": None,
            "num_turns": None, "permission_denials": None, "stop_reason": None, "is_error": None,
            "terminal_reason": None}


def call_claude(prompt: str, runner: Callable = subprocess.run, timeout: float = CALL_TIMEOUT) -> dict:
    """One `claude -p` call. Never raises for a failed call; the result carries `exit_code` and `error`.

    The result keeps a fixed list of fields from the tool's JSON output (the reply, the usage and the model id),
    not the whole output.
    """
    scratch = tempfile.mkdtemp(prefix="wf_author_")  # empty, outside the repository
    t0 = time.perf_counter()
    try:
        proc = runner(CLAUDE_ARGS, input=prompt, capture_output=True, encoding="utf-8", cwd=scratch,
                      timeout=timeout)
    except FileNotFoundError:
        return _failed(EXIT_MISSING, "the 'claude' command was not found on PATH")
    except subprocess.TimeoutExpired:
        return _failed(EXIT_TIMEOUT, f"the claude call did not finish within {timeout} seconds")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    seconds = round(time.perf_counter() - t0, 2)
    if proc.returncode != 0:
        out = _failed(proc.returncode, ((proc.stderr or "").strip() or (proc.stdout or "").strip())[:2000]
                      or f"claude exited with code {proc.returncode}")
        out["seconds"] = seconds
        return out
    try:
        data = json.loads(proc.stdout)
        if not isinstance(data, dict):
            raise ValueError("the JSON output is not an object")
    except ValueError as exc:
        out = _failed(EXIT_BAD_OUTPUT, f"claude exited 0 but its output is not a JSON object: {exc}")
        out["seconds"] = seconds
        return out
    model_usage = data.get("modelUsage") if isinstance(data.get("modelUsage"), dict) else {}
    model_ids = list(model_usage)
    return {
        "exit_code": 1 if data.get("is_error") else 0,
        "error": str(data.get("result"))[:2000] if data.get("is_error") else None,
        "reply": data.get("result") if isinstance(data.get("result"), str) else None,
        "model": model_ids[0] if model_ids else None, "model_ids": model_ids,
        "usage": data.get("usage"), "model_usage": model_usage or None,
        "total_cost_usd": data.get("total_cost_usd"), "duration_ms": data.get("duration_ms"),
        "duration_api_ms": data.get("duration_api_ms"), "num_turns": data.get("num_turns"),
        "permission_denials": data.get("permission_denials"), "stop_reason": data.get("stop_reason"),
        "is_error": data.get("is_error"), "terminal_reason": data.get("terminal_reason"), "seconds": seconds,
    }


def run_problem(result: dict) -> str | None:
    """Why a successful call makes the run invalid (protocol: no tool use, a Sonnet 5.5 model id), or None."""
    if result.get("num_turns") != 1:
        return f"num_turns is {result.get('num_turns')!r}, not 1: the call used a tool or took more than one turn"
    if result.get("permission_denials"):
        return f"the call tried to use a tool: {result['permission_denials']!r}"
    ids = result.get("model_ids") or []
    if not ids:
        return "the tool returned no model id"
    other = [m for m in ids if not str(m).startswith(MODEL)]
    if other:
        return f"the tool returned a model id other than {MODEL}: {other}"
    return None


# ---------------------------------------------------------------- the log and the loop

def read_log(log_path: Path) -> list[dict]:
    if not Path(log_path).exists():
        return []
    return [json.loads(line) for line in Path(log_path).read_text().splitlines() if line.strip()]


def count_calls(log_path: Path) -> int:
    """Calls made so far, in all policies, whatever their outcome."""
    return len(read_log(log_path))


def append_log(log_path: Path, entry: dict) -> None:
    with open(log_path, "a") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        fh.flush()


def _summary(check: dict | None) -> dict:
    if check is None:
        return {"validator": None, "dev_states": None, "dev_disagreements": None, "dev_first": None, "passed": False}
    v = check["validator"]
    return {"validator": {k: v[k] for k in ("ok", "errors", "warnings", "states_reaching_terminal",
                                            "unverified_reaching_outcome")},
            "dev_states": check["dev"]["states"], "dev_disagreements": check["dev"]["disagreements"],
            "dev_first": check["dev"]["first"], "passed": check["passed"]}


def freeze(flow_obj: dict, out_path: Path) -> None:
    """Write the flow once. The file is created exclusively: it is never overwritten."""
    try:
        with open(out_path, "x") as fh:
            fh.write(json.dumps(flow_obj, indent=2) + "\n")
    except FileExistsError:
        raise AlreadyFrozen(f"{out_path} already exists; a frozen flow does not change") from None


def author(policy: str, policy_text: str, out_path: Path, log_path: Path,
           call_model: Callable[[str], dict] = call_claude, dev: list | None = None,
           max_attempts: int = MAX_ATTEMPTS, max_calls: int = MAX_CALLS,
           say: Callable[[str], None] = lambda s: None) -> dict:
    """Draft, check and revise until a flow passes or the attempts are used up; freeze the result.

    Raises AuthorError (BudgetExhausted, InvalidRun, AlreadyFrozen, CallFailed) and then writes no flow file.
    Returns {"status": "passed" | "failed", "attempts", "calls_total", "frozen": bool, "check"}.
    """
    out_path, log_path = Path(out_path), Path(log_path)
    if out_path.exists():
        raise AlreadyFrozen(f"{out_path} already exists; a frozen flow does not change")
    dev = dev_states() if dev is None else dev

    # Replay the log. A run the protocol calls invalid stays invalid. The replies already obtained for this policy
    # are attempts (a call that failed is not), and the last one is what a revision starts from.
    mine = [e for e in read_log(log_path) if e.get("policy") == policy]
    bad = [e for e in mine if e.get("run_problem")]
    if bad:
        raise InvalidRun(f"the log holds an invalid run for policy {policy}: {bad[0]['run_problem']}")
    prior = [e for e in mine if e.get("exit_code") == 0 and e.get("reply") is not None]
    attempt = len(prior)
    last_flow = last_check = last_error = None
    if prior:
        last_flow, last_error = extract_flow(prior[-1]["reply"])
        last_check = check_flow(last_flow, dev) if last_flow is not None else None

    while True:
        if last_check is not None and last_check["passed"]:
            freeze(last_flow, out_path)
            return {"status": "passed", "attempts": attempt, "calls_total": count_calls(log_path),
                    "frozen": True, "check": last_check}
        if attempt >= max_attempts:
            if last_flow is not None:
                freeze(last_flow, out_path)
            return {"status": "failed", "attempts": attempt, "calls_total": count_calls(log_path),
                    "frozen": last_flow is not None, "check": last_check}
        if count_calls(log_path) >= max_calls:
            raise BudgetExhausted(f"the log already holds {count_calls(log_path)} calls and the limit is "
                                  f"{max_calls}; refusing another")
        kind = "draft" if attempt == 0 else "revision"
        prompt = (draft_prompt(policy_text) if attempt == 0
                  else revision_prompt(policy_text, last_flow, last_check, last_error))
        result = call_model(prompt)
        ok = result.get("exit_code") == 0
        problem = run_problem(result) if ok else None
        flow_obj = error = check = None
        if ok and not problem:
            flow_obj, error = extract_flow(result.get("reply"))
            check = check_flow(flow_obj, dev) if flow_obj is not None else None
        entry = {"time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "policy": policy,
                 "attempt": attempt + 1, "kind": kind, "model_requested": MODEL, "command": CLAUDE_ARGS,
                 "prompt": prompt, **result, "run_problem": problem, "parse_error": error, **_summary(check)}
        append_log(log_path, entry)
        if not ok:
            say(f"  attempt {attempt + 1} ({kind}): the call failed with exit code {result.get('exit_code')}")
            raise CallFailed(result.get("exit_code"), result.get("error") or "the claude call failed")
        if problem:
            say(f"  attempt {attempt + 1} ({kind}): invalid run")
            raise InvalidRun(problem)
        what = ("no flow in the reply" if check is None else
                f"validator ok={check['validator']['ok']}, development disagreements={check['dev']['disagreements']}")
        say(f"  attempt {attempt + 1} ({kind}): {result.get('seconds')} s, model {result.get('model')}, {what}")
        attempt, last_flow, last_check, last_error = attempt + 1, flow_obj, check, error


# ---------------------------------------------------------------- command line

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Have claude-sonnet-5-5 write the refund flow, check it, freeze it.")
    ap.add_argument("--policy", choices=sorted(POLICIES), required=True)
    ap.add_argument("--out", type=Path, help="where to freeze the flow (default: the policy's flow file)")
    ap.add_argument("--log", type=Path, default=LOG_PATH, help="the call log (default: author_log.jsonl)")
    args = ap.parse_args(argv)
    cfg = POLICIES[args.policy]
    out = args.out or cfg["out"]

    def say(line: str) -> None:
        print(line, flush=True)

    say(f"policy {args.policy}: up to {MAX_ATTEMPTS} attempts, call limit {MAX_CALLS}, "
        f"{count_calls(args.log)} calls in the log already")
    try:
        result = author(args.policy, Path(cfg["policy"]).read_text(), out, args.log, say=say)
    except AuthorError as exc:
        print(f"stopped: {exc}", file=sys.stderr, flush=True)
        return exc.code
    check = result["check"]
    if result["status"] == "passed":
        say(f"passed after {result['attempts']} attempt(s); froze {out}; {result['calls_total']} calls in the log")
        return EXIT_PASSED
    shown = "no flow could be read from the last reply, so nothing was frozen" if not result["frozen"] else (
        f"froze the last flow as it is in {out}")
    detail = ""
    if check:
        detail = (f"; validator ok={check['validator']['ok']}, development disagreements="
                  f"{check['dev']['disagreements']}")
    say(f"failed after {result['attempts']} attempts{detail}; {shown}; {result['calls_total']} calls in the log")
    return EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
