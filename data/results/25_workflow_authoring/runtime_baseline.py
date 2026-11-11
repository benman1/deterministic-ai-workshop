"""The runtime baseline: a small local model applies the refund policy to each case (docs/workflow_authoring_plan.md, task 2.1).

    .venv/bin/python data/results/25_workflow_authoring/runtime_baseline.py --limit 3    # 3 cases, 9 generations
    .venv/bin/python data/results/25_workflow_authoring/runtime_baseline.py              # all 516 cases, 1,548 generations

The model is `Qwen/Qwen3-1.7B` from the Hugging Face cache, loaded offline in float32 the way
`05_langgraph_cascade.ipynb` loads it (cell 33, line 775 of the notebook file: `AutoModelForCausalLM.from_pretrained(LOCAL,
dtype=torch.float32).eval()`), with the chat template's `enable_thinking=False`, greedy decoding and at most 8 new
tokens. It is the book's small-model tier, not an LLM-tier model. The script loads the weights from the snapshot folder
of the cache and never touches the network; if the model is not in the cache it stops and names the cache path.

The prompt holds `policy_small.md`, one case in one of the three wordings of `wordings.py`, and a request for one word:
`full`, `partial` or `deny`. The prompt says nothing about verification: every runtime case is a verified state.

The cases are the protocol's: the 16 boundary combinations (days 1, 2, 13 and 14 crossed with flex and airline), then 500
verified states drawn with `random.Random(23).sample(...)` from the 1,448 verified states that are not one of those 16
(taken in the order of `flow.DOMAIN`). That is 516 cases, each in 3 wordings, case by case, so `--limit N` runs the
first N cases and 3 x N generations.

Output, one JSON line per generation, appended to `runtime_outputs.jsonl` and flushed at once:
    case, kind, days, flex, airline, wording   which generation this is
    expected                                   the policy function's outcome (`flow.reference` for a verified customer)
    reply                                      the model's text, exactly as decoded
    outcome                                    the reply read as `full`, `partial` or `deny`, or null if it is not exactly one
                                               of them (a reply with none of the three words, or more than one, is invalid)
    prompt_tokens, new_tokens, hit_limit       tokens in the prompt, tokens generated (a stop token counts), and whether the
                                               model was still going when the 8-token limit ended it
    seconds, swap_used_mb                      wall seconds for this generation (model load excluded) and swap in use after it
One log line per generation goes to standard output with the same facts.

Resume: a (case, wording) pair already in the output file is skipped, so a stopped run carries on where it was. A last
line cut off by a kill (no newline, not JSON) is dropped and its pair is done again. A line that is not JSON, a pair that
appears twice, or a record that does not belong to this run stops the run with the line number: appending would hide it.
The output file is locked while a run holds it, so a second run cannot double a pair.

`runtime_manifest.json` records the model path and commit, the settings, the prompt template, the policy file's hash and,
for every run, swap and load average before the model is loaded, the library versions, the counts and the exit code. Runs
add entries; the first is never overwritten. A manifest from other settings, another policy text or another model commit
stops the run, because outputs of different settings must not be mixed.

Machine care: if swap used is above 95% before the model is loaded, the script checks once a minute for up to 30 minutes,
then goes on and says so. It starts no other process but one `sysctl` read, and ends none.

Exit codes: 0 every requested pair is in the output (or was already); 1 the run could not start or had to stop (model not
in the cache or not loadable, bad `--limit`, damaged output or manifest, output locked, 5 generations in a row failed);
3 some generations failed and were skipped (run again to retry them).

No environment variable or process command line is read or printed. The Python `anthropic` package and any API key are not used.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, NamedTuple, Sequence, TextIO

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flow as flowlib  # noqa: E402
import wordings  # noqa: E402

MODEL_ID = "Qwen/Qwen3-1.7B"
MAX_NEW_TOKENS = 8
RANDOM_SEED, RANDOM_N = 23, 500
BOUNDARY_DAYS = (1, 2, 13, 14)  # the two policy lines (2 and 14 days) and the day before each
WORDING_NAMES = tuple(wordings.WORDINGS)
OUTCOMES = ("full", "partial", "deny")
POLICY_PATH = HERE / "policy_small.md"
OUT_PATH = HERE / "runtime_outputs.jsonl"
MANIFEST_PATH = HERE / "runtime_manifest.json"
PROMPT_TEMPLATE = "{policy}\n\nCase:\n{case}\n\nApply the policy to the case. Answer with one word only: full, partial or deny."

SWAP_LIMIT = 0.95  # wait while swap used is above this share of swap total
SWAP_MAX_WAIT, SWAP_STEP = 30 * 60, 60  # seconds: wait up to 30 minutes, checking every minute
MAX_FAILURES_IN_A_ROW = 5
EXIT_OK, EXIT_ERROR, EXIT_SKIPPED = 0, 1, 3


class UserError(Exception):
    """Something the person running the script can fix; the message says what and where."""


class Case(NamedTuple):
    id: str
    kind: str  # "boundary" or "random"
    days: int
    flex: bool
    airline: bool


class Generation(NamedTuple):
    text: str  # decoded answer, special tokens removed
    prompt_tokens: int
    new_tokens: int  # tokens generated, a stop token included
    hit_limit: bool  # the model had not stopped when the new-token limit ended it


class Model(NamedTuple):
    generate: Callable[[str], Generation]  # the user message -> the answer
    info: dict  # library versions and load time, for the manifest


# ---- cases, prompt, reply parser --------------------------------------------------------------

def case_id(kind: str, days: int, flex: bool, airline: bool) -> str:
    return f"{kind}-d{days}-{'flex' if flex else 'std'}-{'airline' if airline else 'customer'}"


def build_cases() -> list[Case]:
    """The 16 boundary combinations, then 500 random verified states (seed 23), in a fixed order."""
    boundary = [(d, f, a) for d in BOUNDARY_DAYS for f in (False, True) for a in (False, True)]
    skip = set(boundary)
    population = [s for s in flowlib.DOMAIN if s.verified and (s.days, s.flex, s.airline) not in skip]
    chosen = random.Random(RANDOM_SEED).sample(population, RANDOM_N)
    cases = [Case(case_id("boundary", d, f, a), "boundary", d, f, a) for d, f, a in boundary]
    cases += [Case(case_id("random", s.days, s.flex, s.airline), "random", s.days, s.flex, s.airline) for s in chosen]
    return cases


def expected(case: Case) -> str:
    """The policy function's outcome for the case, whose customer is verified."""
    return flowlib.reference(flowlib.State(case.days, case.flex, case.airline, True))


def build_prompt(policy: str, case: Case, wording: str) -> str:
    return PROMPT_TEMPLATE.format(policy=policy.strip(), case=wordings.render(wording, case.days, case.flex, case.airline))


_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
_WORD = re.compile(r"[a-z]+")


def parse_outcome(reply: str) -> str | None:
    """`full`, `partial` or `deny` if the reply holds exactly one of those words (case and punctuation ignored), else None.

    A think block is not an answer: a finished one is removed, an unfinished one (the token limit ended the reply inside it)
    cuts the reply there. "denied" is not "deny", and "full or partial" is two answers, so both are invalid."""
    if not isinstance(reply, str):
        raise TypeError(f"reply must be text, got {type(reply).__name__}")
    text = _THINK_BLOCK.sub(" ", reply)
    if "<think>" in text:
        text = text.split("<think>", 1)[0]
    found = {w for w in _WORD.findall(text.lower()) if w in OUTCOMES}
    return next(iter(found)) if len(found) == 1 else None


# ---- the model --------------------------------------------------------------------------------

def make_generator(tok, net, torch_mod, max_new_tokens: int = MAX_NEW_TOKENS) -> Callable[[str], Generation]:
    """Wrap a tokenizer and a causal model: one user message in, one greedy answer out, thinking off."""
    eos = net.generation_config.eos_token_id
    stop_ids = set(eos if isinstance(eos, (list, tuple)) else [eos if eos is not None else tok.eos_token_id])

    def generate(user_message: str) -> Generation:
        prompt = tok.apply_chat_template([{"role": "user", "content": user_message}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
        enc = tok(prompt, return_tensors="pt")
        n_prompt = int(enc["input_ids"].shape[1])
        with torch_mod.inference_mode():
            out = net.generate(**enc, do_sample=False, temperature=None, top_p=None, top_k=None,
                               max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
        new = out[0, n_prompt:].tolist()
        stopped = bool(new) and new[-1] in stop_ids
        body = new[:-1] if stopped else new
        return Generation(tok.decode(body, skip_special_tokens=True), n_prompt, len(new), not stopped and len(new) >= max_new_tokens)

    return generate


def default_cache_dir() -> Path:
    try:
        from huggingface_hub import constants
        return Path(constants.HF_HUB_CACHE)
    except Exception:  # noqa: BLE001 - without the library, use its default place
        return Path.home() / ".cache" / "huggingface" / "hub"


def _missing_files(snap: Path) -> list[str]:
    missing = [f for f in ("config.json", "tokenizer.json") if not (snap / f).is_file()]
    index = snap / "model.safetensors.index.json"
    if index.is_file():
        try:
            shards = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
        except (ValueError, KeyError, AttributeError, TypeError):
            return missing + ["model.safetensors.index.json (unreadable)"]
        missing += [s for s in shards if not (snap / s).exists()]  # exists() follows the link, so a half download shows
    elif not (snap / "model.safetensors").exists():
        missing.append("weights (model.safetensors, or model.safetensors.index.json with its shards)")
    return missing


def find_snapshot(model_id: str = MODEL_ID, cache_dir=None) -> Path:
    """The folder of the cached model, checked to be complete. Raises UserError naming the cache path if it is not."""
    cache = Path(cache_dir) if cache_dir else default_cache_dir()
    repo = cache / ("models--" + model_id.replace("/", "--"))
    snaps = repo / "snapshots"
    if not snaps.is_dir():
        raise UserError(f"{model_id} is not in the Hugging Face cache {cache} (no {snaps}); the run is offline, so the "
                        f"model has to be downloaded into that cache first")
    names = sorted(p.name for p in snaps.iterdir() if p.is_dir())
    ref = repo / "refs" / "main"
    order = []
    if ref.is_file() and ref.read_text(encoding="utf-8").strip() in names:
        order.append(ref.read_text(encoding="utf-8").strip())
    order += [n for n in names if n not in order]
    first_problem = None
    for name in order:
        missing = _missing_files(snaps / name)
        if not missing:
            return snaps / name
        first_problem = first_problem or f"snapshot {name} lacks {', '.join(missing)}"
    raise UserError(f"{model_id} is incomplete in the Hugging Face cache {cache}: "
                    f"{first_problem or 'no snapshot folder under ' + str(snaps)}")


def one_line(text, limit: int = 200) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def load_qwen(snapshot: Path) -> Model:
    """Load tokenizer and weights from the snapshot folder, on CPU in float32, with no network."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # the sysctl read forks after the tokenizer has run
    try:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:
        raise UserError(f"cannot import {e.name}; run this script with .venv/bin/python") from None
    t0 = time.perf_counter()
    try:
        tok = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
        net = AutoModelForCausalLM.from_pretrained(str(snapshot), dtype=torch.float32, local_files_only=True).eval()
    except Exception as e:  # noqa: BLE001 - whatever the library raised, the person is told the path and the error type
        raise UserError(f"cannot load {MODEL_ID} offline from {snapshot} (Hugging Face cache {snapshot.parents[2]}): "
                        f"{type(e).__name__}: {one_line(e)}") from None
    info = {"torch": torch.__version__, "transformers": transformers.__version__, "threads": torch.get_num_threads(),
            "parameters": sum(p.numel() for p in net.parameters()), "load_seconds": round(time.perf_counter() - t0, 1)}
    return Model(make_generator(tok, net, torch), info)


# ---- machine care -----------------------------------------------------------------------------

_SWAP = re.compile(r"total = ([\d.]+)([KMG]).*?used = ([\d.]+)([KMG])")
_UNIT_MB = {"K": 1 / 1024, "M": 1.0, "G": 1024.0}


def parse_swap(text: str):
    """(used, total) in megabytes from the text of `sysctl -n vm.swapusage`, or None if it cannot be read."""
    m = _SWAP.search(text or "")
    if not m:
        return None
    total, total_unit, used, used_unit = m.groups()
    return float(used) * _UNIT_MB[used_unit], float(total) * _UNIT_MB[total_unit]


def read_swap():
    """(used, total) swap in megabytes, or None. A read of the system's counters; it changes nothing."""
    try:
        return parse_swap(subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=5).stdout)
    except (OSError, subprocess.SubprocessError):
        return None


def wait_for_swap(reader, sleep, *, limit: float = SWAP_LIMIT, max_wait: int = SWAP_MAX_WAIT, step: int = SWAP_STEP,
                  on_wait: Callable[[float, int], None] | None = None) -> dict:
    """Wait while swap used is above `limit` of swap total: check every `step` seconds for up to `max_wait`, then go on.
    Returns the last reading, the number of checks, the seconds waited and whether it gave up waiting."""
    waited = checks = 0
    while True:
        reading = reader()
        checks += 1
        fraction = None if reading is None or not reading[1] else reading[0] / reading[1]
        result = {"checks": checks, "waited_seconds": waited, "gave_up": False, "fraction": fraction,
                  "used_mb": None if reading is None else reading[0], "total_mb": None if reading is None else reading[1]}
        if fraction is None or fraction <= limit:
            return result
        if waited >= max_wait:
            result["gave_up"] = True
            return result
        if on_wait:
            on_wait(fraction, waited)
        sleep(step)
        waited += step


def emit(log: TextIO, line: str) -> None:
    """One log line, flushed at once so a reader of the log sees it while the run is going."""
    log.write(line + "\n")
    log.flush()


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---- the output file --------------------------------------------------------------------------

def repair_torn_tail(path: Path) -> str | None:
    """A last line with no newline is the write a kill cut short. If it is complete JSON, add the newline; if not, drop it.
    Returns "completed", "dropped" or None (nothing to repair)."""
    if not path.is_file():
        return None
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return None
    cut = data.rfind(b"\n") + 1
    try:
        if isinstance(json.loads(data[cut:]), dict):
            with path.open("ab") as f:
                f.write(b"\n")
            return "completed"
    except ValueError:
        pass
    os.truncate(path, cut)
    return "dropped"


def read_done(path: Path, cases: Sequence[Case]) -> set[tuple[str, str]]:
    """(case, wording) pairs in the output file. Anything that does not belong to this run stops it with the line number."""
    by_id = {c.id: c for c in cases}
    seen: dict[tuple[str, str], int] = {}
    if not path.is_file():
        return set()
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            where = f"{path.name} line {n}"
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError
            except ValueError:
                raise UserError(f"{where} is not a JSON object; fix or remove it before running again") from None
            case, wording = row.get("case"), row.get("wording")
            if case not in by_id:
                raise UserError(f"{where}: {case!r} is not a known case of this run (seed {RANDOM_SEED}, {len(cases)} cases)")
            if wording not in WORDING_NAMES:
                raise UserError(f"{where}: {wording!r} is not a known wording ({', '.join(WORDING_NAMES)})")
            c = by_id[case]
            if (row.get("days"), row.get("flex"), row.get("airline")) != (c.days, c.flex, c.airline):
                raise UserError(f"{where}: the state in the record does not match the state of case {case}")
            if (case, wording) in seen:
                raise UserError(f"{where}: ({case}, {wording}) appears twice (first on line {seen[(case, wording)]})")
            seen[(case, wording)] = n
    return set(seen)


# ---- the manifest -----------------------------------------------------------------------------

def load_manifest(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        m = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(m, dict) or not isinstance(m.get("runs"), list):
            raise ValueError
    except ValueError:
        raise UserError(f"{path.name} is not a manifest this script wrote (a JSON object with a list of runs); "
                        f"it is kept as it is, so fix or move it before running again") from None
    return m


def write_manifest(path: Path, manifest: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def fixed_fields(snapshot: Path, policy: str) -> dict:
    return {
        "plan_task": "2.1",
        "model": MODEL_ID,
        "model_path": str(snapshot),
        "model_commit": snapshot.name,
        "settings": {"dtype": "float32", "enable_thinking": False, "do_sample": False, "max_new_tokens": MAX_NEW_TOKENS,
                     "offline": True, "random_seed": RANDOM_SEED, "random_cases": RANDOM_N,
                     "boundary_cases": len(BOUNDARY_DAYS) * 4, "boundary_days": list(BOUNDARY_DAYS),
                     "cases": len(BOUNDARY_DAYS) * 4 + RANDOM_N, "generations": (len(BOUNDARY_DAYS) * 4 + RANDOM_N) * len(WORDING_NAMES),
                     "wordings": list(WORDING_NAMES)},
        "prompt_template": PROMPT_TEMPLATE,
        "policy_file": POLICY_PATH.name,
        "policy_sha256": hashlib.sha256(policy.encode("utf-8")).hexdigest(),
    }


def check_same_settings(old: dict, new: dict) -> None:
    for key in ("model", "model_commit", "settings", "prompt_template", "policy_sha256"):
        if key in old and old[key] != new[key]:
            raise UserError(f"the manifest was written for other {key.replace('_', ' ')}; outputs of different settings must "
                            f"not be mixed, so use another --out and --manifest for this run")


# ---- the loop ---------------------------------------------------------------------------------

def run_pairs(generate: Callable[[str], Generation], pairs: Sequence[tuple[Case, str]], policy: str, sink: TextIO, log: TextIO,
              stats: dict, *, clock: Callable[[], float], swap_reader, first_number: int, total: int) -> None:
    """Generate for each (case, wording), write a JSON line and a log line as each finishes. `stats` counts as it goes."""
    streak = 0
    for i, (case, wording) in enumerate(pairs):
        number = first_number + i
        prompt = build_prompt(policy, case, wording)
        t0 = clock()
        try:
            gen = generate(prompt)
            outcome = parse_outcome(gen.text)
        except Exception as e:  # noqa: BLE001 - one failed generation is logged and skipped; KeyboardInterrupt still stops the run
            stats["skipped"] += 1
            streak += 1
            reason = f"{type(e).__name__}: {one_line(e)}"
            emit(log, f"SKIP [{number}/{total}] {case.id} {wording}: {reason}")
            if streak >= MAX_FAILURES_IN_A_ROW:
                raise UserError(f"{MAX_FAILURES_IN_A_ROW} generations in a row failed, so something is wrong with the "
                                f"model or the machine; stopping. Last error: {reason}") from None
            continue
        seconds = clock() - t0
        streak = 0
        swap = swap_reader()
        want = expected(case)
        rec = {"case": case.id, "kind": case.kind, "days": case.days, "flex": case.flex, "airline": case.airline,
               "wording": wording, "expected": want, "reply": gen.text, "outcome": outcome,
               "prompt_tokens": gen.prompt_tokens, "new_tokens": gen.new_tokens, "hit_limit": gen.hit_limit,
               "seconds": round(seconds, 3), "swap_used_mb": None if swap is None else round(swap[0], 1)}
        sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
        sink.flush()
        stats["written"] += 1
        stats["invalid"] += outcome is None
        stats["correct"] += outcome == want
        verdict = "invalid" if outcome is None else ("ok" if outcome == want else "WRONG")
        shown = outcome if outcome is not None else f"invalid {one_line(gen.text, 40)!r}"
        emit(log, f"[{number}/{total}] {case.id} {wording} -> {shown} (expected {want}, {verdict}) {seconds:.2f} s, "
                  f"{gen.prompt_tokens}+{gen.new_tokens} tokens, swap {'?' if swap is None else f'{swap[0]:.0f}'} MB")


def machine_text(reading: dict) -> str:
    try:
        load = "load average " + ", ".join(f"{v:.1f}" for v in os.getloadavg())
    except OSError:
        load = "load average unknown"
    swap = "swap unknown" if reading["used_mb"] is None else f"swap {reading['used_mb']:.0f} of {reading['total_mb']:.0f} MB"
    return f"{load}; {swap}"


def run(args: argparse.Namespace, *, loader, preflight, swap_reader, sleep, clock, log: TextIO) -> int:
    if args.limit is not None and args.limit < 1:
        raise UserError(f"--limit must be a whole number of 1 or more, got {args.limit}")
    out, manifest_path = Path(args.out), Path(args.manifest)
    cases = build_cases()
    scope = cases[: args.limit] if args.limit else cases
    pairs = [(c, w) for c in scope for w in WORDING_NAMES]
    try:
        policy = POLICY_PATH.read_text(encoding="utf-8")
    except OSError as e:
        raise UserError(f"cannot read the policy {POLICY_PATH}: {e.strerror}") from None
    snapshot = preflight(cache_dir=args.cache_dir)
    fixed = fixed_fields(snapshot, policy)
    manifest = load_manifest(manifest_path)
    if manifest is not None:
        check_same_settings(manifest, fixed)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as sink:
        try:
            fcntl.flock(sink, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise UserError(f"another run holds {out}; one run at a time writes to a file, so wait for it or stop it") from None
        torn = repair_torn_tail(out)
        if torn:
            emit(log, f"{out.name}: {'dropped a torn last line (no newline, not JSON); its pair is done again' if torn == 'dropped' else 'added the missing newline to a complete last line'}")
        done = read_done(out, cases)
        todo = [p for p in pairs if (p[0].id, p[1]) not in done]
        before = len(pairs) - len(todo)
        emit(log, f"runtime_baseline: {len(scope)} cases x {len(WORDING_NAMES)} wordings = {len(pairs)} generations; "
                  f"already done: {before}; to do: {len(todo)}")
        if not todo:
            emit(log, f"nothing to do: every selected (case, wording) pair is already in {out.name}")
            return EXIT_OK
        reading = wait_for_swap(swap_reader, sleep, on_wait=lambda fraction, waited: emit(
            log, f"swap used is {fraction:.1%}, above {SWAP_LIMIT:.0%}; waiting 60 s ({waited} of {SWAP_MAX_WAIT} s waited)"))
        if reading["gave_up"]:
            emit(log, f"swap used is still {reading['fraction']:.1%} after {SWAP_MAX_WAIT} s; going on anyway")
        try:
            load = list(round(v, 2) for v in os.getloadavg())
        except OSError:
            load = []
        run_entry = {"started_utc": now_utc(), "limit": args.limit, "model_commit": snapshot.name, "pairs_before": before,
                     "pairs_todo": len(todo), "swap_used_mb": reading["used_mb"], "swap_total_mb": reading["total_mb"],
                     "swap_fraction": reading["fraction"], "load_average": load,
                     "swap_wait": {k: reading[k] for k in ("checks", "waited_seconds", "gave_up")}}
        record = {**(manifest or {}), **fixed, "runs": [*(manifest or {"runs": []})["runs"], run_entry]}
        write_manifest(manifest_path, record)
        emit(log, f"machine: {machine_text(reading)}")
        stats = {"written": 0, "skipped": 0, "invalid": 0, "correct": 0}
        code = None
        try:
            emit(log, f"loading {MODEL_ID} offline from {snapshot}")
            model = loader(snapshot)
            run_entry.update(model.info)
            write_manifest(manifest_path, record)
            emit(log, f"model loaded: {', '.join(f'{k} {v}' for k, v in model.info.items())}")
            run_pairs(model.generate, todo, policy, sink, log, stats, clock=clock, swap_reader=swap_reader,
                      first_number=before + 1, total=len(pairs))
            code = EXIT_SKIPPED if stats["skipped"] else EXIT_OK
            emit(log, f"done: written {stats['written']}, skipped {stats['skipped']}, invalid replies {stats['invalid']}, "
                      f"matching the policy {stats['correct']} of {stats['written']}")
            return code
        except UserError:
            code = EXIT_ERROR
            raise
        finally:
            run_entry.update({"finished_utc": now_utc(), **stats, "exit_code": code})
            write_manifest(manifest_path, record)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="runtime_baseline.py", description=(
        "Ask Qwen3-1.7B (offline, greedy, thinking off, at most 8 new tokens) to apply the Meridian refund policy to 516 cases "
        "in 3 wordings, and write one JSON line per generation."))
    p.add_argument("--limit", type=int, default=None, help="run only the first N cases (each in 3 wordings); default all 516")
    p.add_argument("--out", default=str(OUT_PATH), help=f"JSONL file to append to; default {OUT_PATH.name} next to this script")
    p.add_argument("--manifest", default=str(MANIFEST_PATH), help=f"manifest to write; default {MANIFEST_PATH.name} next to this script")
    p.add_argument("--cache-dir", default=None, help="Hugging Face cache folder holding models--Qwen--Qwen3-1.7B; default the library's")
    return p


def main(argv: list[str] | None = None, *, loader: Callable[[Path], Model] = load_qwen, preflight=find_snapshot,
         swap_reader=read_swap, sleep=time.sleep, clock=time.perf_counter, log: TextIO | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run(args, loader=loader, preflight=preflight, swap_reader=swap_reader, sleep=sleep, clock=clock,
                   log=log or sys.stdout)
    except UserError as e:
        print(f"error: {e}", file=sys.stderr, flush=True)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
