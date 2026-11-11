"""Summarize the 3-case probe of runtime_baseline.py and apply the plan's 240-minute rule (plan task 2.2).

Reads the JSON lines the probe appended to runtime_outputs.jsonl, projects the time for the full run from the
mean seconds per generation, and writes runtime_probe.json. The raw records are copied into that file whole, so
the probe lines can be deleted from runtime_outputs.jsonl afterwards without losing anything.

The decision is "stop" when the projection is above the limit (240 minutes), compared on the unrounded number,
and "launch" otherwise. A "stop" is a result, not an error: the exit code is 0 either way. Exit code 2 means the
input or the output path was unusable, and then nothing is written.

Usage: .venv/bin/python data/results/25_workflow_authoring/probe_summary.py
"""
import argparse
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import runtime_baseline as rb  # noqa: E402  (imports no torch; it loads torch only inside load_qwen)

LIMIT_MINUTES = 240
TOTAL_GENERATIONS = len(rb.build_cases()) * len(rb.WORDING_NAMES)  # 516 cases x 3 wordings = 1,548
PROBE_PATH = HERE / "runtime_probe.json"
EXIT_OK, EXIT_ERROR = 0, 2
MACHINE_KEYS = ("load_average", "swap_used_mb", "swap_total_mb", "threads")


class ProbeError(Exception):
    """Something the person running the script can fix; the message says what and where."""


def load_records(path: Path) -> list[dict]:
    """The JSON objects in a JSON-lines file, blank lines skipped. A bad line stops with its number."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as e:
        raise ProbeError(f"cannot read {path}: {e.strerror}") from None
    records = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            raise ProbeError(f"{Path(path).name} line {n} is not JSON") from None
        if not isinstance(row, dict):
            raise ProbeError(f"{Path(path).name} line {n} is not a JSON object")
        records.append(row)
    return records


def summarize(records: list[dict], *, total: int = TOTAL_GENERATIONS, limit_minutes: float = LIMIT_MINUTES) -> dict:
    """The probe's timing, the projection for `total` generations and the decision against `limit_minutes`."""
    if not records:
        raise ProbeError("no generations to summarize: the probe has not written any lines")
    seen: dict[tuple, int] = {}
    seconds = []
    for n, rec in enumerate(records, 1):
        s = rec.get("seconds") if isinstance(rec, dict) else None
        if isinstance(s, bool) or not isinstance(s, (int, float)) or not math.isfinite(s) or s <= 0:
            raise ProbeError(f"record {n}: seconds must be a positive finite number, got {s!r}")
        pair = (rec.get("case"), rec.get("wording"))
        if pair in seen:
            raise ProbeError(f"record {n}: ({pair[0]}, {pair[1]}) appears twice (first as record {seen[pair]})")
        seen[pair] = n
        seconds.append(float(s))
    mean = statistics.fmean(seconds)
    projected = mean * total / 60
    over = projected > limit_minutes  # the unrounded number decides
    outcomes = {name: 0 for name in (*rb.OUTCOMES, "invalid")}
    for rec in records:
        outcomes[rec.get("outcome") if rec.get("outcome") in rb.OUTCOMES else "invalid"] += 1
    return {
        "task": "2.2",
        "probe_generations": len(records),
        "total_generations": total,
        "seconds_per_generation": {"mean": round(mean, 3), "median": round(statistics.median(seconds), 3),
                                   "min": round(min(seconds), 3), "max": round(max(seconds), 3)},
        "projected_minutes": round(projected, 1),
        "projected_minutes_at_fastest": round(min(seconds) * total / 60, 1),
        "limit_minutes": limit_minutes,
        "seconds_per_generation_allowed": round(limit_minutes * 60 / total, 3),
        "over_limit": over,
        "decision": "stop" if over else "launch",
        "invalid_replies": outcomes["invalid"],
        "matching_policy": sum(1 for r in records if r.get("outcome") in rb.OUTCOMES and r.get("outcome") == r.get("expected")),
        "outcomes": outcomes,
        "machine": None,
        "generations": records,
    }


def machine_from_manifest(path: Path) -> dict | None:
    """Load average, swap and thread count of the last run in the manifest, or None if there is no manifest or no run."""
    path = Path(path)
    if not path.is_file():
        return None
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ProbeError(f"{path} cannot be read as JSON") from None
    runs = manifest.get("runs") if isinstance(manifest, dict) else None
    if not runs or not isinstance(runs[-1], dict):
        return None
    return {k: runs[-1][k] for k in MACHINE_KEYS if k in runs[-1]}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="probe_summary.py", description=(
        "Project the time of the full runtime baseline from the 3-case probe and write runtime_probe.json."))
    p.add_argument("--outputs", default=str(rb.OUT_PATH), help="the probe's JSON lines; default runtime_outputs.jsonl next to this script")
    p.add_argument("--out", default=str(PROBE_PATH), help="file to write; default runtime_probe.json next to this script")
    p.add_argument("--manifest", default=str(rb.MANIFEST_PATH), help="runtime manifest to take the machine state from, if present")
    p.add_argument("--generations", type=int, default=TOTAL_GENERATIONS, help="generations in the full run; default 1548")
    p.add_argument("--limit-minutes", type=float, default=LIMIT_MINUTES, help="stop if the projection is above this; default 240")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.generations < 1:
            raise ProbeError(f"--generations must be a whole number of 1 or more, got {args.generations}")
        if not args.limit_minutes > 0:
            raise ProbeError(f"--limit-minutes must be above 0, got {args.limit_minutes}")
        result = summarize(load_records(Path(args.outputs)), total=args.generations, limit_minutes=args.limit_minutes)
        result["machine"] = machine_from_manifest(Path(args.manifest))
        try:
            Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        except OSError as e:
            raise ProbeError(f"cannot write {args.out}: {e.strerror}") from None
    except ProbeError as e:
        print(f"error: {e}", file=sys.stderr, flush=True)
        return EXIT_ERROR
    s = result["seconds_per_generation"]
    print(f"probe: {result['probe_generations']} generations, mean {s['mean']:.1f} s (fastest {s['min']:.1f} s); projected "
          f"{result['projected_minutes']:.1f} minutes for {args.generations} generations, limit {args.limit_minutes:g}; "
          f"decision: {result['decision']}", flush=True)
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
