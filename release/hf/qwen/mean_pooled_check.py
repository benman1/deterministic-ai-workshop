"""Run mean_pooled_example.py on the 200 test messages and compare it with the stored head (task 1.2 of docs/hf_meanpool_plan.md).

    python mean_pooled_check.py --folder MODEL_FOLDER [--limit 5] [--list FILES.json] [--out mean_pooled_check.json]

MODEL_FOLDER is the Hub copy of the Qwen router repo with `head_mean_pooled.safetensors` and `mean_pooled_example.py`
beside the weights. The check starts the example as a child process (`python -u mean_pooled_example.py <folder>
<message> ...`, offline), reads one `route | message` line per message and prints one line per 20 messages with the
running count. It recomputes the routes from the head file and `qwen_features.npz` alone (`features @ weight.T`, no
model), and compares the example's routes with that recomputation, with the stored `mean_pooled_head.test_pred` of
results.json and with the true labels. Features came from the base model and the example reads the packaged one, so
0 differing messages also shows that the packaged backbone equals the base.

The record (`mean_pooled_check.json`) holds the count, the per-message routes and seconds, the seconds until the first
line (model load plus one message), the mean seconds per message after it and the child's peak memory. `--limit N`
checks the first N messages as a probe: it states no acceptance count. `--list` checks every file of the folder against
a `<target>.files.json` (size and SHA-256) first and stops if one differs.

The exit code is 0 when everything matches, 1 when a file, a route or the example itself is wrong, and 2 when the call
was wrong (a missing folder, head or example, a head file that is not the stored one, a bad `--limit`). The record
holds no path of the machine. Only numpy and safetensors are needed here; the model runs in the child."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
HF = HERE.parent
SOURCES = HF / "sources"
HEAD_NAME = "head_mean_pooled.safetensors"
EXAMPLE_NAME = "mean_pooled_example.py"
SEPARATOR = " | "
EVERY = 20                  # one progress line per 20 messages
_clock = time.perf_counter  # every timing below reads this name, so a test can script the times
TASK = "1.2 of docs/hf_meanpool_plan.md"
VERSIONS = ("torch", "transformers", "numpy", "safetensors")


class UsageError(Exception):
    """The call was wrong before the example ran. The exit code is 2."""


def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_test_messages(rows_path) -> tuple[list[str], list[str], list[str]]:
    """(ids, texts, labels) of the test rows in file order."""
    rows = [json.loads(line) for line in Path(rows_path).read_text().splitlines()]
    test = [r for r in rows if r["split"] == "test"]
    return [r["id"] for r in test], [r["text"] for r in test], [r["label"] for r in test]


def expected_routes(head_path, features_path, ids: list[str]) -> list[str]:
    """The route of each id from the head file and the stored mean vectors alone: argmax of `mean @ weight.T`.

    Written out here, apart from fit_mean_head.py, so that the check does not rest on the code that fitted the head."""
    import numpy as np
    from safetensors import safe_open

    with safe_open(str(head_path), framework="numpy") as f:
        weight, routes = f.get_tensor("weight"), f.metadata()["routes"].split(",")
    with np.load(features_path, allow_pickle=False) as z:
        index = {str(i): k for k, i in enumerate(z["ids"])}
        mean = z["mean"].astype(np.float64)
    missing = [i for i in ids if i not in index]
    if missing:
        raise ValueError(f"{len(missing)} ids are not in the feature file, the first is {missing[0]}")
    scores = mean[[index[i] for i in ids]] @ weight.T
    return [routes[int(k)] for k in scores.argmax(axis=1)]


def parse_line(line: str) -> tuple[str, str]:
    route, sep, text = line.partition(SEPARATOR)
    if not sep:
        raise ValueError(f"the line {line[:60]!r} has no {SEPARATOR!r} between the route and the message")
    return route, text


def summarise(ids, got, expected, stored, labels) -> dict:
    """Counts for the messages that have an output line: right, and how many differ from each reference."""
    n = len(got)
    right = sum(g == y for g, y in zip(got, labels))
    differing = [i for i, g, e in zip(ids, got, expected) if g != e]
    from_stored = sum(g != s for g, s in zip(got, stored))
    return {"n": n, "right": right, "differing_from_recomputed": len(differing),
            "differing_from_stored": from_stored, "differing_ids": differing}


def check_files(folder: Path, listing: list[dict]) -> list[str]:
    """Every listed file is in the folder with the listed size and SHA-256."""
    problems = []
    for item in listing:
        path = folder / item["path"]
        if not path.is_file():
            problems.append(f"{item['path']}: missing from the folder")
        elif path.stat().st_size != item["bytes"]:
            problems.append(f"{item['path']}: {path.stat().st_size} bytes, the list says {item['bytes']}")
        elif sha256_of(path) != item["sha256"]:
            problems.append(f"{item['path']}: sha256 differs from the list")
    return problems


def run_example(example: Path, folder: Path, texts: list[str], on_line, timeout: float):
    """Start the example with every message as an argument and call `on_line(index, route, text, seconds)` per line.

    Returns (exit code, stderr tail, peak memory in MB of the child, seconds to the first line, problems)."""
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    problems: list[str] = []
    with tempfile.TemporaryFile("w+") as err:
        t0 = _clock()
        proc = subprocess.Popen([sys.executable, "-u", str(example), str(folder), *texts], stdout=subprocess.PIPE,
                                stderr=err, text=True, env=env)
        timer = threading.Timer(timeout, proc.kill)
        timer.start()
        first, last, count = None, t0, 0
        try:
            for raw in proc.stdout:
                now = _clock()
                try:
                    route, text = parse_line(raw.rstrip("\n"))
                except ValueError as e:
                    problems.append(f"output line {count + 1}: {e}")
                    route, text = "", ""
                if count < len(texts) and text != texts[count] and route:
                    problems.append(f"output line {count + 1} echoes another message than message {count + 1}")
                if first is None:
                    first = now - t0
                on_line(count, route, now - last if count else None)
                last, count = now, count + 1
        finally:
            timer.cancel()
        _, status, usage = os.wait4(proc.pid, 0)   # the child's own peak memory, not the maximum over all children
        proc.returncode = os.waitstatus_to_exitcode(status)
        killed = _clock() - t0 >= timeout
        err.seek(0)
        tail = " / ".join(l.strip() for l in err.read().splitlines()[-5:] if l.strip())
    divisor = 1024 if platform.system() == "Linux" else 1024 * 1024    # ru_maxrss is KB on Linux, bytes on macOS
    if killed:
        problems.append(f"the example ran longer than {timeout:.0f} s and was stopped")
    return proc.returncode, tail, round(usage.ru_maxrss / divisor, 1), first, problems


def _machine() -> str:
    cpu = ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip() + ", "
                break
    except OSError:
        pass
    return f"{cpu}{os.cpu_count()} logical cores, {platform.system()} {platform.machine()}"


def _versions() -> dict:
    from importlib import metadata

    out = {"python": platform.python_version()}
    for name in VERSIONS:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--folder", type=Path, required=True, help="the model folder with the head and the example")
    ap.add_argument("--example", type=Path, help=f"default: <folder>/{EXAMPLE_NAME}")
    ap.add_argument("--head", type=Path, help=f"default: <folder>/{HEAD_NAME}")
    ap.add_argument("--rows", type=Path, default=SOURCES / "meridian_triage.jsonl")
    ap.add_argument("--features", type=Path, default=SOURCES / "qwen_features.npz")
    ap.add_argument("--results", type=Path, default=HERE / "results.json", help="the results.json with mean_pooled_head")
    ap.add_argument("--list", type=Path, help="a <target>.files.json: check every file of the folder against it first")
    ap.add_argument("--out", type=Path, default=HERE / "mean_pooled_check.json")
    ap.add_argument("--limit", type=int, help="check only the first N messages (a probe)")
    ap.add_argument("--timeout", type=float, default=3600.0, help="seconds before the example is stopped")
    return ap


def prepare(a):
    """Everything the run needs, or a UsageError. Returns the inputs as a dict."""
    folder = a.folder
    head = a.head or folder / HEAD_NAME
    example = a.example or folder / EXAMPLE_NAME
    for what, path in (("model folder", folder), (HEAD_NAME, head), ("example", example), ("rows file", a.rows),
                       ("feature file", a.features), ("results file", a.results)):
        if not (path.is_dir() if what == "model folder" else path.is_file()):
            raise UsageError(f"{what} not found: {path}")
    block = json.loads(a.results.read_text()).get("mean_pooled_head")
    if not block:
        raise UsageError(f"{a.results} has no mean_pooled_head block: run fit_mean_head.py first")
    if sha256_of(head) != block["sha256"]:
        raise UsageError(f"{head.name} has another sha256 than the stored head ({block['sha256'][:12]}): "
                         f"this check is for the head that results.json describes")
    if sha256_of(a.features) != block["features"]["sha256"]:
        raise UsageError(f"{a.features.name} has another sha256 than the features the head was fitted on")
    ids, texts, labels = load_test_messages(a.rows)
    if ids != block["test_ids"]:
        raise UsageError("the test ids of the rows file differ from mean_pooled_head.test_ids")
    if a.limit is not None and not 1 <= a.limit <= len(ids):
        raise UsageError(f"--limit must be between 1 and {len(ids)}, not {a.limit}")
    n = a.limit or len(ids)
    return {"folder": folder, "head": head, "example": example, "block": block, "ids": ids[:n], "texts": texts[:n],
            "labels": labels[:n], "stored": block["test_pred"][:n],
            "expected": expected_routes(head, a.features, ids[:n]), "n": n, "full": len(ids)}


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)

    def say(line: str) -> None:
        print(line, flush=True)

    try:
        p = prepare(a)
        listing = None
        if a.list:
            listing = json.loads(a.list.read_text())
            if not isinstance(listing, list) or not listing:
                raise UsageError(f"{a.list.name} is not a non-empty list of files")
    except (UsageError, ValueError, OSError) as e:
        print(f"mean_pooled_check: {e}", file=sys.stderr)
        return 2
    n, probe = p["n"], a.limit is not None
    record = {"task": TASK, "command": "mean_pooled_check", "date": _now(), "machine": _machine(),
              "versions": _versions(), "folder": p["folder"].name, "offline": True, "probe": probe, "n": n,
              "head": {"file": HEAD_NAME, "sha256": sha256_of(p["head"]), "bytes": p["head"].stat().st_size},
              "example": {"file": p["example"].name, "sha256": sha256_of(p["example"])},
              "expected_right": None if probe else p["block"]["test"]["k"], "problems": [], "ok": False}
    problems = record["problems"]
    if listing is not None:
        say(f"check: hashing {len(listing)} files of the folder against {a.list.name}")
        file_problems = check_files(p["folder"], listing)
        record["files"] = {"listed": len(listing), "matched": len(listing) - len(file_problems), "list": a.list.name}
        if file_problems:
            problems.extend(file_problems)
            for line in file_problems:
                print(f"mean_pooled_check: {line}", file=sys.stderr)
            return _finish(a, record, say)
        say(f"check: {len(listing)} of {len(listing)} files match the list (size and SHA-256)")

    got: list[str] = []
    seconds: list = []
    window: list[float] = []

    def on_line(i: int, route: str, gap) -> None:
        got.append(route)
        seconds.append(gap)
        if gap is not None:
            window.append(gap)
        done = i + 1
        if done % EVERY == 0 or done == n:
            s = summarise(p["ids"][:done], got, p["expected"][:done], p["stored"][:done], p["labels"][:done])
            per = f"{sum(window[-EVERY:]) / len(window[-EVERY:]):.3f} s per message" if window else "first message"
            say(f"check: {done}/{n} messages, {s['right']} of {done} right so far, "
                f"{s['differing_from_recomputed']} differing from the recomputed head, {per}")

    say(f"check: running {p['example'].name} on {n} test messages ({'probe, ' if probe else ''}offline, one process)")
    t0 = _clock()
    code, tail, peak, first, run_problems = run_example(p["example"], p["folder"], p["texts"], on_line, a.timeout)
    total = _clock() - t0
    problems.extend(run_problems)
    if code != 0:
        problems.append(f"the example ended with exit code {code}" + (f": {tail}" if tail else ""))
    if len(got) != n:
        problems.append(f"the example printed {len(got)} of {n} lines")
    s = summarise(p["ids"][:len(got)], got, p["expected"][:len(got)], p["stored"][:len(got)], p["labels"][:len(got)])
    if s["differing_ids"]:
        problems.append(f"{s['differing_from_recomputed']} of {len(got)} routes differ from the head recomputed from the "
                        f"features: {', '.join(s['differing_ids'][:10])}")
    if s["differing_from_stored"]:
        problems.append(f"{s['differing_from_stored']} of {len(got)} routes differ from mean_pooled_head.test_pred")
    if not probe and not problems and s["right"] != record["expected_right"]:
        problems.append(f"{s['right']} of {n} right, the stored count is {record['expected_right']}")
    gaps = [g for g in seconds if g is not None]
    record.update(
        right=s["right"], differing_from_recomputed=s["differing_from_recomputed"],
        differing_from_stored=s["differing_from_stored"], differing_ids=s["differing_ids"],
        seconds_to_first_line=round(first, 3) if first is not None else None,
        seconds_per_message=round(statistics.fmean(gaps), 4) if gaps else None,
        seconds_per_message_median=round(statistics.median(gaps), 4) if gaps else None,
        total_seconds=round(total, 2), peak_rss_mb=peak,
        messages=[{"id": i, "route": g, "recomputed": e, "right": g == y, "seconds": None if t is None else round(t, 4)}
                  for i, g, e, y, t in zip(p["ids"], got, p["expected"], p["labels"], seconds)])
    return _finish(a, record, say)


def _finish(a, record: dict, say) -> int:
    record["ok"] = not record["problems"]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(record, indent=2) + "\n")
    if record["ok"]:
        if record.get("right") is not None:
            say(f"check: ok. {record['right']} of {record['n']} right, {record['differing_from_recomputed']} differing from "
                f"the recomputed head, {record['differing_from_stored']} differing from the stored predictions; "
                f"{record['seconds_per_message']} s per message, peak {record['peak_rss_mb']} MB")
        return 0
    for line in record["problems"]:
        print(f"mean_pooled_check: {line}", file=sys.stderr)
    say(f"check: FAILED, {len(record['problems'])} problem(s); the record is {a.out.name}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
