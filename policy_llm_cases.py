"""The 300 refund cases and the one prompt for the policy study (`docs/policy_llm_plan.md`, task 1.1).

The study asks whether a small language model returns the outcome a written refund policy requires.
The policy, the plain function and the Z3 check are the ones in notebook 07 (`07_policy_check.ipynb`).
This script reads that notebook's code cells, so the rules are not copied by hand and cannot drift from
what the notebook checks. The notebook itself is never written to.

    .venv/bin/python policy_llm_cases.py            # build and write the files below
    .venv/bin/python policy_llm_cases.py --check    # rebuild in memory, compare with the files on disk

Files written to `data/results/26_policy_llm/`
    cases.jsonl      one JSON object per case, in the order a run reads them
                     id        0 to n-1; the position in the file
                     days      days before departure
                     flex      true for a flexible fare
                     airline   true when the airline cancelled
                     plain     the outcome of the notebook's `plain` function: full, partial or deny
                     source    "generator" (drawn as the notebook draws) or "top-up" (added for a threshold)
                     case_text the one sentence that describes the case in the prompt
    prompt.txt       the prompt with the placeholder {case} where the case sentence goes
    cases.meta.json  seed, counts, the SHA-256 of cases.jsonl, prompt.txt and the notebook, the z3 version

How the cases are drawn
    The notebook draws `days = randint(0, 60)`, `flex` with probability 0.3 and `airline` with
    probability 0.15 after `random.seed(m.SEED)`. Random draws rarely land on the days where the
    outcome changes, so the set is topped up: each of the 8 values (days 1, 2, 13, 14, each with
    flex both ways) gets at least 10 cases in which the airline did not cancel (an airline
    cancellation is a full refund whatever the day, so those cases do not test a threshold). The
    first `base` draws of the generator are kept and the top-ups fill the rest of the 300; `base` is the
    largest number for which that fits. The rows are then shuffled with the same seed, so a run on the
    first 20 sees both kinds.

The prompt
    Fixed here, before any model runs, and not changed after results exist. It is the five rules
    exactly as the notebook's `POLICY` names them, a one-line legend for the three outcome words, the
    case as one sentence, and "Answer with one word: full, partial or deny." The legend is not a rule: the
    notebook names the outcomes `partial` and `deny` but the rule names say "half" and "none".

Failures
    A notebook that cannot be read, or whose cells no longer hold `POLICY`, `check` and `plain`, stops
    the script with `error: ...` and exit code 1, as does a case set that cannot meet the threshold
    counts, or a Z3 verdict that differs from the plain function. Nothing is written in those cases.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Callable

import meridian as m

ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "07_policy_check.ipynb"
OUT_DIR = ROOT / "data" / "results" / "26_policy_llm"

N_CASES = 300
MIN_PER_THRESHOLD = 10
THRESHOLD_DAYS = (1, 2, 13, 14)
THRESHOLD_COMBOS = tuple((d, f) for d in THRESHOLD_DAYS for f in (False, True))
OUTCOMES = ("full", "partial", "deny")
INSTRUCTION = "Answer with one word: full, partial or deny."
LEGEND = "Outcomes: full is a full refund, partial is half the fare, deny is no refund."
INTRO = "A travel company decides refunds for cancelled bookings with these rules:"


class UserError(Exception):
    """A problem the person running the script can fix; printed as `error: ...`, no traceback."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --- the notebook's code -------------------------------------------------------------------------

class Notebook:
    """The pieces of notebook 07 this study uses: `policy`, `check`, `plain`, `z3_version`."""

    def __init__(self, policy: list, check: Callable, plain: Callable[[dict], str], z3_version: str):
        self.policy = policy
        self.check = check
        self.plain = plain
        self.z3_version = z3_version


def _code_cells(path: Path) -> list[str]:
    try:
        nb = json.loads(path.read_text())
        return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise UserError(f"cannot read notebook {path}: {exc}") from exc


def _only(cells: list[str], marker: str, path: Path) -> str:
    hits = [c for c in cells if marker in c]
    if len(hits) != 1:
        raise UserError(f"{path.name}: expected one code cell containing {marker!r}, found {len(hits)}")
    return hits[0]


def _function_source(cell: str, name: str, path: Path) -> str:
    """The source of `def name` from a cell, without the loops and prints around it."""
    tree = ast.parse(cell)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(cell, node)
    raise UserError(f"{path.name}: no `def {name}` in the cell that mentions it")


def load_notebook(path: Path = NOTEBOOK) -> Notebook:
    """Run the notebook's rule cell, and take `check` and `plain` out of the cells that define them."""
    cells = _code_cells(path)
    rules = _only(cells, "POLICY = [", path)
    check_src = _function_source(_only(cells, "def check(", path), "check", path)
    plain_src = _function_source(_only(cells, "def plain(", path), "plain", path)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="pkg_resources")  # z3 4.12 imports it; harmless
        try:
            import z3
        except ImportError as exc:
            raise UserError("z3 is not installed: run `uv pip install --python .venv/bin/python -r requirements.txt`") from exc
    ns: dict[str, Any] = {"__name__": "notebook07"}
    prelude = ("import time\nfrom z3 import Solver, Bool, Int, And, Or, Not, Implies, sat, unsat, BoolVal\n")
    try:
        exec(prelude + rules, ns)
        exec(check_src, ns)
        exec(plain_src, ns)
    except Exception as exc:  # a notebook edit can break any of these in any way
        raise UserError(f"{path.name}: running its rule cells failed: {type(exc).__name__}: {exc}") from exc
    if not isinstance(ns.get("POLICY"), list) or not ns["POLICY"]:
        raise UserError(f"{path.name}: POLICY is not a non-empty list")
    return Notebook(ns["POLICY"], ns["check"], ns["plain"], z3.get_version_string())


# --- the cases -----------------------------------------------------------------------------------

def generator_draws(n: int, seed: int = m.SEED) -> list[dict]:
    """The first n cases of the notebook's generator: the same calls in the same order after the seed."""
    rng = random.Random(seed)
    return [dict(days=rng.randint(0, 60), flex=rng.random() < 0.3, airline=rng.random() < 0.15) for _ in range(n)]


def threshold_counts(cases: list[dict]) -> dict[tuple[int, bool], int]:
    """Cases per threshold-adjacent (days, flex) value in which the airline did not cancel."""
    counts = {c: 0 for c in THRESHOLD_COMBOS}
    for c in cases:
        key = (c["days"], c["flex"])
        if not c["airline"] and key in counts:
            counts[key] += 1
    return counts


def _deficits(cases: list[dict], minimum: int) -> dict[tuple[int, bool], int]:
    return {k: max(0, minimum - v) for k, v in threshold_counts(cases).items()}


def case_sentence(days: int, flex: bool, airline: bool) -> str:
    """The case in one sentence, as the prompt shows it."""
    if isinstance(days, bool) or not isinstance(days, int) or days < 0:
        raise ValueError(f"days must be a whole number of 0 or more, got {days!r}")
    if not isinstance(flex, bool) or not isinstance(airline, bool):
        raise ValueError(f"flex and airline must be true or false, got {flex!r} and {airline!r}")
    who = "airline" if airline else "customer"
    fare = "flexible" if flex else "standard"
    unit = "day" if days == 1 else "days"
    return f"The {who} cancelled a {fare} fare booking {days} {unit} before departure."


def build_cases(nb: Notebook, n: int = N_CASES, minimum: int = MIN_PER_THRESHOLD, seed: int = m.SEED) -> list[dict]:
    """n cases: the largest generator prefix that leaves room for the top-ups, then the top-ups, shuffled."""
    needed = minimum * len(THRESHOLD_COMBOS)
    if n < needed:
        raise UserError(f"{n} cases cannot hold {minimum} for each of {len(THRESHOLD_COMBOS)} threshold values ({needed} needed)")
    draws = generator_draws(n, seed)
    for base in range(n, -1, -1):
        deficits = _deficits(draws[:base], minimum)
        if base + sum(deficits.values()) <= n:
            break
    else:  # unreachable while n >= needed, kept so a changed rule fails loudly
        raise UserError("no generator prefix leaves room for the threshold top-ups")
    rows = [dict(c, source="generator") for c in draws[:base]]
    for (days, flex), missing in deficits.items():
        rows += [dict(days=days, flex=flex, airline=False, source="top-up") for _ in range(missing)]
    if len(rows) != n:
        raise UserError(f"built {len(rows)} cases, expected {n}")
    random.Random(seed).shuffle(rows)
    out = []
    for i, r in enumerate(rows):
        out.append(dict(id=i, days=r["days"], flex=r["flex"], airline=r["airline"], plain=nb.plain(r),
                        source=r["source"], case_text=case_sentence(r["days"], r["flex"], r["airline"])))
    return out


def verify_with_solver(nb: Notebook, cases: list[dict]) -> None:
    """Notebook 07's `check` must allow the plain outcome and refuse the other two, on every case."""
    for c in cases:
        facts = dict(days=c["days"], flex=c["flex"], airline=c["airline"])
        allowed = [o for o in OUTCOMES if nb.check(facts, o)[0] == "allowed"]
        if allowed != [c["plain"]]:
            raise UserError(f"case {c['id']} {facts}: plain says {c['plain']!r}, Z3 allows {allowed}")


# --- the prompt ----------------------------------------------------------------------------------

def render_prompt_template(policy: list) -> str:
    """The prompt with `{case}` where the case sentence goes. Rule text is each rule's own name."""
    names = [str(rule[0]) for rule in policy]
    if any("{" in n or "}" in n for n in names):
        raise UserError("a rule name contains a brace, which would break the prompt template")
    lines = [INTRO, *[f"- {n}" for n in names], LEGEND, "", "{case}", "", INSTRUCTION]
    return "\n".join(lines) + "\n"


def fill_prompt(template: str, case_text: str) -> str:
    return template.replace("{case}", case_text)


# --- files ---------------------------------------------------------------------------------------

def cases_bytes(cases: list[dict]) -> bytes:
    return "".join(json.dumps(c) + "\n" for c in cases).encode()


def build_all(notebook: Path = NOTEBOOK, n: int = N_CASES, minimum: int = MIN_PER_THRESHOLD) -> dict[str, bytes]:
    """Every output file as bytes, built and verified, nothing written."""
    nb = load_notebook(notebook)
    cases = build_cases(nb, n, minimum)
    verify_with_solver(nb, cases)
    template = render_prompt_template(nb.policy)
    cases_b = cases_bytes(cases)
    counts = threshold_counts(cases)
    meta = dict(
        seed=m.SEED, n_cases=len(cases), min_per_threshold=minimum,
        generator_cases=sum(c["source"] == "generator" for c in cases),
        top_up_cases=sum(c["source"] == "top-up" for c in cases),
        threshold_counts={f"days={d},flex={str(f).lower()}": v for (d, f), v in counts.items()},
        plain_outcomes={o: sum(c["plain"] == o for c in cases) for o in OUTCOMES},
        z3_agrees_on=len(cases), z3_version=nb.z3_version,
        cases_sha256=sha256_bytes(cases_b), prompt_sha256=sha256_bytes(template.encode()),
        notebook_sha256=sha256_bytes(notebook.read_bytes()), notebook=notebook.name,
    )
    return {"cases.jsonl": cases_b, "prompt.txt": template.encode(),
            "cases.meta.json": (json.dumps(meta, indent=2) + "\n").encode()}


def write_all(files: dict[str, bytes], out: Path = OUT_DIR) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (out / name).write_bytes(data)


def check_all(files: dict[str, bytes], out: Path = OUT_DIR) -> list[str]:
    """Names of files on disk that are missing or differ from what a rebuild gives."""
    bad = []
    for name, data in files.items():
        p = out / name
        if not p.exists() or p.read_bytes() != data:
            bad.append(name)
    return bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--notebook", type=Path, default=NOTEBOOK)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--n", type=int, default=N_CASES)
    ap.add_argument("--min-per-threshold", type=int, default=MIN_PER_THRESHOLD)
    ap.add_argument("--check", action="store_true", help="rebuild in memory and compare with the files on disk; write nothing")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    try:
        files = build_all(args.notebook, args.n, args.min_per_threshold)
        if args.check:
            bad = check_all(files, args.out)
            if bad:
                raise UserError(f"differs from a rebuild or missing in {args.out}: {', '.join(bad)}")
            print(f"ok: {', '.join(files)} match a rebuild ({time.perf_counter() - t0:.1f} s)", flush=True)
            return 0
        write_all(files, args.out)
    except UserError as exc:
        print(f"error: {exc}", file=sys.stderr, flush=True)
        return 1
    meta = json.loads(files["cases.meta.json"])
    print(f"wrote {args.out}: {meta['n_cases']} cases ({meta['generator_cases']} generator, {meta['top_up_cases']} top-up), "
          f"Z3 agrees with plain on {meta['z3_agrees_on']}, outcomes {meta['plain_outcomes']}", flush=True)
    print(f"threshold counts (airline did not cancel): {meta['threshold_counts']}", flush=True)
    print(f"cases sha256 {meta['cases_sha256'][:16]}, prompt sha256 {meta['prompt_sha256'][:16]} ({time.perf_counter() - t0:.1f} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
