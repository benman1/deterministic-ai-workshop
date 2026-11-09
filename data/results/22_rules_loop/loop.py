"""Score a rule list on the Meridian train and calibration splits and write round_N.json.

Usage (from any directory):
    .venv/bin/python data/results/22_rules_loop/loop.py RULES_FILE ROUND [--show]

A rules file defines RULES: {route: [regular expression, ...]}. A group fires on a message when any of
its patterns matches (`re.search`, case-insensitive). This script reads the train and calibration
splits only. The test split is refused by name, and test rows in the data file are dropped as each
line is read, so none is kept in memory or reaches a score or a file.

--show prints the calibration misfires (a group fired and its route is not the gold label) and the
calibration non-firings (no group fired) with texts and labels. That listing is what the rule author
sees before a revision (protocol.md, step 3).

Loads no model. Needs only the standard library.
"""
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # data/results/22_rules_loop -> repo root
sys.path.insert(0, str(ROOT))
from meridian import DATA, ROUTES  # noqa: E402  (the route names and the data path; imports numpy only)

SPLITS = ("train", "calibration")
MIN_FIRINGS = 5  # protocol.md step 4: at least 5 calibration firings
KEEP_RULE = "calibration precision >= 0.90 (right * 10 >= firings * 9) with >= 5 firings"


# ---------- data ----------

def load_rows(splits=SPLITS, path=DATA):
    """Return {split: [rows]} for the requested splits. Refuses the test split."""
    if "test" in splits:
        raise ValueError("the test split is not loaded here: it is scored once, by score_test.py")
    out = {s: [] for s in splits}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["split"] in out:
                out[r["split"]].append(r)
            # any other row (the test split) is dropped here and never stored
    return out


# ---------- rules ----------

def load_rules(path):
    """Import a rules file and return its RULES, checked: known routes, lists of valid patterns."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"rules file not found: {path}")
    spec = importlib.util.spec_from_file_location(f"rules_file_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rules = getattr(module, "RULES", None)
    if not isinstance(rules, dict):
        raise ValueError(f"{path.name} must define RULES as a dict of route -> list of patterns")
    for route, patterns in rules.items():
        if route not in ROUTES:
            raise ValueError(f"{path.name}: unknown route {route!r}; routes are {ROUTES}")
        if not isinstance(patterns, list) or not all(isinstance(p, str) for p in patterns):
            raise ValueError(f"{path.name}: route {route!r} needs a list of pattern strings")
        for p in patterns:
            try:
                re.compile(p, re.IGNORECASE)
            except re.error as e:
                raise ValueError(f"{path.name}: route {route!r} has an invalid pattern {p!r}: {e}") from e
    return rules


def fires(rules, text):
    """The routes whose group fires on this text, in the order of RULES."""
    return [route for route, patterns in rules.items()
            if any(re.search(p, text, re.IGNORECASE) for p in patterns)]


def answer(rules, keep, text):
    """The route a rule answers with, or None. Only kept groups count, and exactly one must fire."""
    hit = [route for route in fires(rules, text) if route in keep]
    return hit[0] if len(hit) == 1 else None


# ---------- scoring ----------

def score(rules, rows):
    per_route = {route: {"firings": 0, "right": 0} for route in rules}
    any_fired = exactly_one = exactly_one_right = 0
    for r in rows:
        hit = fires(rules, r["text"])
        for route in hit:
            per_route[route]["firings"] += 1
            per_route[route]["right"] += route == r["label"]
        any_fired += bool(hit)
        if len(hit) == 1:
            exactly_one += 1
            exactly_one_right += hit[0] == r["label"]
    for v in per_route.values():
        v["precision"] = v["right"] / v["firings"] if v["firings"] else None
    n = len(rows)
    return {
        "n": n,
        "any_fired": any_fired,
        "coverage_any": any_fired / n if n else None,
        "exactly_one_fired": exactly_one,
        "exactly_one_right": exactly_one_right,
        "no_group_fired": n - any_fired,
        "per_route": per_route,
    }


def keep_rule(per_route):
    """Routes whose group is kept: at least 5 firings and right * 10 >= firings * 9."""
    return [route for route, v in per_route.items()
            if v["firings"] >= MIN_FIRINGS and v["right"] * 10 >= v["firings"] * 9]


def misfires(rules, rows):
    """Rows on which a group fired for a route that is not the gold label."""
    out = []
    for r in rows:
        hit = fires(rules, r["text"])
        wrong = [route for route in hit if route != r["label"]]
        if wrong:
            out.append({"id": r["id"], "label": r["label"], "fired": hit, "wrong": wrong, "text": r["text"]})
    return out


def non_firings(rules, rows):
    return [r for r in rows if not fires(rules, r["text"])]


def with_kept(rules, keep, rows):
    got = [(answer(rules, keep, r["text"]), r["label"]) for r in rows]
    got = [(a, y) for a, y in got if a is not None]
    return {"answered": len(got), "right": sum(a == y for a, y in got)}


# ---------- one round ----------

def run(rules_path, round_number, data_path=DATA, out_dir=HERE, show=False):
    rules_path = Path(rules_path)
    rules = load_rules(rules_path)
    rows = load_rows(SPLITS, path=data_path)
    scored = {s: score(rules, rows[s]) for s in SPLITS}
    keep = keep_rule(scored["calibration"]["per_route"])
    mis = misfires(rules, rows["calibration"])
    non = non_firings(rules, rows["calibration"])
    result = {
        "round": round_number,
        "rules_file": rules_path.name,
        "rules_file_sha256": hashlib.sha256(rules_path.read_bytes()).hexdigest(),
        "splits_read": list(SPLITS),
        "keep_rule": KEEP_RULE,
        "kept": keep,
        "splits": scored,
        "with_kept": {s: with_kept(rules, keep, rows[s]) for s in SPLITS},
        "calibration_misfires": [{k: m[k] for k in ("id", "label", "fired", "wrong")} for m in mis],
        "calibration_non_firings": [r["id"] for r in non],
    }
    out = Path(out_dir) / f"round_{round_number}.json"
    out.write_text(json.dumps(result, indent=1) + "\n")
    if show:
        print_summary(result, mis, non)
    return out


def print_summary(result, mis, non):
    for s in SPLITS:
        sc = result["splits"][s]
        print(f"\n{s}: n={sc['n']} any group fired={sc['any_fired']} exactly one={sc['exactly_one_fired']} "
              f"(right {sc['exactly_one_right']}) none={sc['no_group_fired']}", flush=True)
        for route, v in sc["per_route"].items():
            p = "  n/a" if v["precision"] is None else f"{v['precision']:.3f}"
            print(f"  {route:22s} firings {v['firings']:4d} right {v['right']:4d} precision {p}", flush=True)
    print(f"\nkept ({KEEP_RULE}): {result['kept']}")
    print(f"answered with kept groups: {result['with_kept']}")
    print(f"\n--- {len(mis)} calibration misfires (label | wrong groups | text) ---")
    for m in mis:
        print(f"{m['id']} | {m['label']} | {','.join(m['wrong'])} | {m['text']}")
    print(f"\n--- {len(non)} calibration non-firings (label | text) ---")
    for r in non:
        print(f"{r['id']} | {r['label']} | {r['text']}")


def main(argv):
    show = "--show" in argv
    args = [a for a in argv if a != "--show"]
    if len(args) != 2:
        print("usage: loop.py RULES_FILE ROUND [--show]", file=sys.stderr)
        return 2
    try:
        round_number = int(args[1])
        if round_number < 1:
            raise ValueError
    except ValueError:
        print(f"error: round must be a whole number of 1 or more, got {args[1]!r}", file=sys.stderr)
        return 2
    try:
        out = run(args[0], round_number, show=show)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
