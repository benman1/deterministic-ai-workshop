"""The 100 cases and the prompt for notebook 07's 49-rule policy (`docs/policy_llm_plan.md`, task 3.3, float).

Task 1.1 fixed 300 cases for the five-rule policy. This script does the same for the long policy of notebook 07
(cell "Where a solver beats tests: a long policy"): 48 generated rules that partition the cases by fare class (6), days
band (4) and flexible or standard fare (2), and rule G49, one narrow rule added at the end. Like `policy_llm_cases.py` it
reads the notebook's code cells, so the rules are not copied by hand, and it never writes to the notebook.

    .venv/bin/python policy_llm_long.py            # build and write the files below
    .venv/bin/python policy_llm_long.py --check    # rebuild in memory, compare with the files on disk

Files written to `data/results/26_policy_llm/`
    long_cases.jsonl       one JSON object per case, in the order a run reads them
                           id, fare, days, flex, loyalty, channel, region, amount   the facts of the case
                           plain      the outcome the rules require: full, partial or deny
                           rule       the id of the rule that decides it (the first listed rule that applies)
                           source     rule-cell, band-edge, g49-exact, g49-near or uniform (how the case was drawn)
                           case_text  the one sentence that describes the case in the prompt
    long_prompt.txt        the prompt with the placeholder {case}
    long_cases.meta.json   seed, counts, what G49 does, the SHA-256 of the three inputs, the z3 version

Ground truth: the first listed rule that applies decides
    Notebook 07 states the order in its policy-change cell: "the first rule that applies wins" (`outcome_fn`). The long policy
    is listed as `BIG + [CONFLICT_RULE]`, so G49 is last. It fits one case only, fare class 5, standard fare, day of departure,
    loyalty tier 3, channel 0, region 7, claim of 2000, and that case also fits G5.0.0, which says deny. In the order the
    notebook gives, G5.0.0 decides, so G49 never decides any case; `last_rule_never_decides` in the meta file is a Z3 proof of
    that over every case inside the notebook's bounds. The prompt says that the first rule listed decides, so the task is well
    defined and a model that prefers the later, narrower rule is wrong on that one case. The outcome of each case is computed
    twice, by a Python first-match over the parsed rules (`decide`) and by the notebook's own `outcome_fn` under Z3
    (`z3_outcome`); the build stops if they differ on any case.

The rules in the prompt
    One line per rule, written from the rule's Z3 condition (`rule_line`): "- G3.2.0: fare class 3, 7 to 13 days before
    departure, standard fare: partial". The notebook's rule names for the 48 are codes and G49's name leaves out two of its
    conditions, so the words come from the condition itself. Each condition is read into (fact, comparison, value) triples, and
    `condition_mismatches` proves with Z3 that the triples rebuild a condition equal to the notebook's, for all 49 rules.

How the 100 cases are drawn (fixed here, before any model runs, with `random.Random(m.SEED)`)
    48 rule-cell    one per rule: its fare class and flexibility, days uniform inside its band, the other facts uniform
    24 band-edge    the six days either side of a band edge (1, 2, 6, 7, 13, 14), four cases each, other facts uniform
     1 g49-exact    the one case G49 fits
     7 g49-near     the same case with one fact changed to the nearest other value, one fact at a time
    20 uniform      every fact uniform over the notebook's bounds (96% of these land in the last days band)
    Uniform draws alone would put almost every case in one band and leave most rules untested. No case repeats. The rows are
    shuffled with the same seed, so a run on the first 20 sees several kinds.

Failures
    A notebook that cannot be read, whose cells no longer hold the long policy, whose rule has a shape the renderer has no
    words for, or a Z3 verdict that differs from the Python one stops the script with `error: ...` and exit code 1. Nothing
    is written in those cases.
"""
from __future__ import annotations

import argparse
import ast
import json
import operator
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Callable, NamedTuple, Sequence

import meridian as m
import policy_llm_cases as pc
from policy_llm_cases import UserError, sha256_bytes

ROOT = pc.ROOT
NOTEBOOK = pc.NOTEBOOK
OUT_DIR = pc.OUT_DIR
CASES_FILE, PROMPT_FILE, META_FILE = "long_cases.jsonl", "long_prompt.txt", "long_cases.meta.json"

FACTS = ("fare", "days", "flex", "loyalty", "channel", "region", "amount")   # the order of every sentence and rule line
N_EDGE_EACH = 4
N_UNIFORM = 20
INTRO = ("A travel company decides refunds for bookings with these rules. The rules are in priority order: "
         "when more than one rule fits a case, the first one listed decides.")
# The nearest other value of each fact in the one case G49 fits; one fact is changed per near-miss case.
NEAR_MISS = {"loyalty": 2, "channel": 1, "region": 6, "amount": 1999, "days": 1, "fare": 4, "flex": True}
_WORDS = {"fare": "fare class {}", "loyalty": "loyalty tier {}", "channel": "channel {}", "region": "region {}",
          "amount": "claim of {}"}
_OPS: dict[str, Callable[[Any, Any], bool]] = {"=": operator.eq, ">=": operator.ge, "<=": operator.le}

Triple = tuple[str, str, Any]      # (fact, comparison, value)


class Rule(NamedTuple):
    rid: str                       # "G3.2.0"
    name: str                      # the notebook's name for the rule
    triples: tuple[Triple, ...]    # the condition, read from Z3
    outcome: str                   # full, partial or deny


class LongNotebook(NamedTuple):
    rules: list[Rule]
    z3_rules: list                 # the notebook's (name, condition, outcome), BIG + [CONFLICT_RULE]
    ranges: dict[str, tuple[int, int]]
    bounds: list                   # the notebook's FACT_BOUNDS
    sym: dict[str, Any]            # fact name -> Z3 variable
    outcome_fn: Callable
    rank: dict[str, int]
    z3_version: str


# --- reading the notebook ------------------------------------------------------------------------

def _names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _statements(cell: str, wanted: set[str]) -> ast.Module:
    """The top-level assignments in a cell that only assign `wanted` names, and its `for` loops: the cell's rule
    definitions without the conflict search and the two million random draws that follow them."""
    keep = [n for n in ast.parse(cell).body
            if isinstance(n, ast.For) or (isinstance(n, ast.Assign) and set().union(*[_names(t) for t in n.targets]) <= wanted)]
    return ast.Module(keep, [])


def _triple(e: Any, z3: Any) -> Triple:
    name = e.decl().name()
    if name not in _OPS or e.num_args() != 2:
        raise UserError(f"a rule condition has a part the reader does not know ({e}); only =, >= and <= are read")
    left, right = e.arg(0), e.arg(1)
    if not (z3.is_const(left) and left.decl().kind() == z3.Z3_OP_UNINTERPRETED):
        raise UserError(f"a rule condition compares something other than a fact ({e})")
    if z3.is_int_value(right):
        value: Any = right.as_long()
    elif z3.is_true(right) or z3.is_false(right):
        value = bool(z3.is_true(right))
    else:
        raise UserError(f"a rule condition compares {left} with something other than a number or true/false ({e})")
    return (str(left), name, value)


def _conjuncts(cond: Any, z3: Any) -> tuple[Triple, ...]:
    parts = cond.children() if cond.decl().kind() == z3.Z3_OP_AND else [cond]
    return tuple(_triple(p, z3) for p in parts)


def load_long_notebook(path: Path = NOTEBOOK) -> LongNotebook:
    """Run the notebook's rule cells for the long policy and read every rule into triples."""
    cells = pc._code_cells(path)
    rules_cell = pc._only(cells, "POLICY = [", path)
    big_cell = pc._only(cells, "BIG = []", path)
    fn_cell = pc._only(cells, "def outcome_fn(", path)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="pkg_resources")
        try:
            import z3
        except ImportError as exc:
            raise UserError("z3 is not installed: run `uv pip install --python .venv/bin/python -r requirements.txt`") from exc
    wanted = {"fare", "band", "loyalty", "channel", "region", "amount", "BANDS", "rng", "BIG", "CONFLICT_RULE", "FACT_BOUNDS"}
    fn_nodes = [n for n in ast.parse(fn_cell).body
                if (isinstance(n, ast.FunctionDef) and n.name == "outcome_fn") or (isinstance(n, ast.Assign) and _names(n.targets[0]) == {"RANK"})]
    ns: dict[str, Any] = {"__name__": "notebook07", "random": random, "m": m}
    try:
        exec("from z3 import Solver, Bool, Int, And, Or, Not, Implies, sat, unsat, BoolVal\n" + rules_cell, ns)
        exec(compile(_statements(big_cell, wanted), str(path), "exec"), ns)
        exec(compile(ast.Module(fn_nodes, []), str(path), "exec"), ns)
    except Exception as exc:  # a notebook edit can break any of these in any way
        raise UserError(f"{path.name}: running its long-policy cells failed: {type(exc).__name__}: {exc}") from exc
    missing = [n for n in ("BIG", "CONFLICT_RULE", "FACT_BOUNDS", "outcome_fn", "RANK") if n not in ns]
    if missing:
        raise UserError(f"{path.name}: the long-policy cells no longer define {', '.join(missing)}")
    z3_rules = list(ns["BIG"]) + [ns["CONFLICT_RULE"]]
    sym = {}
    for fact in FACTS:
        if fact not in ns:
            raise UserError(f"{path.name}: no variable {fact!r} in the long-policy cells")
        sym[fact] = ns[fact]
    rules = []
    for name, cond, outcome in z3_rules:
        if outcome not in pc.OUTCOMES:
            raise UserError(f"rule {name!r} has the outcome {outcome!r}, not one of {', '.join(pc.OUTCOMES)}")
        rules.append(Rule(str(name).split()[0], str(name), _conjuncts(cond, z3), outcome))
    bounds: dict[str, dict[str, int]] = {}
    for b in ns["FACT_BOUNDS"]:
        fact, op, value = _triple(b, z3)
        bounds.setdefault(fact, {})[op] = value
    ranges = {}
    for fact in FACTS:
        if fact != "flex":
            if set(bounds.get(fact, {})) != {">=", "<="}:
                raise UserError(f"{path.name}: FACT_BOUNDS has no lower and upper bound for {fact!r}")
            ranges[fact] = (bounds[fact][">="], bounds[fact]["<="])
    return LongNotebook(rules, z3_rules, ranges, list(ns["FACT_BOUNDS"]), sym, ns["outcome_fn"], dict(ns["RANK"]), z3.get_version_string())


def _z3():
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="pkg_resources")
        import z3
    return z3


def condition_mismatches(nb: LongNotebook) -> list[str]:
    """Ids of the rules whose triples do not rebuild the notebook's own condition (or outcome); [] when all 49 do."""
    z3 = _z3()
    bad = []
    for rule, (_, cond, outcome) in zip(nb.rules, nb.z3_rules):
        parts = []
        for fact, op, value in rule.triples:
            v = z3.BoolVal(value) if isinstance(value, bool) else z3.IntVal(value)
            parts.append(_OPS[op](nb.sym[fact], v))      # python's ==, >=, <= on Z3 terms build the Z3 comparison
        s = z3.Solver()
        s.add(z3.Xor(z3.And(*parts), cond))
        if s.check() != z3.unsat or rule.outcome != outcome:
            bad.append(rule.rid)
    return bad


# --- the words -----------------------------------------------------------------------------------

def _days_words(ops: dict[str, Any]) -> str:
    if set(ops) == {"="}:
        return f"{ops['=']} {'day' if ops['='] == 1 else 'days'} before departure"
    if set(ops) == {">=", "<="}:
        return f"{ops['>=']} to {ops['<=']} days before departure"
    raise UserError(f"days is compared in a way the reader has no words for ({sorted(ops)}); it reads = or a >= and <= pair")


def condition_words(triples: Sequence[Triple]) -> str:
    """A condition in words, in the fixed order of FACTS: "fare class 3, 7 to 13 days before departure, standard fare"."""
    by_fact: dict[str, dict[str, Any]] = {}
    for fact, op, value in triples:
        if fact not in FACTS:
            raise UserError(f"a rule mentions {fact!r}, which has no words here (known: {', '.join(FACTS)})")
        if op in by_fact.setdefault(fact, {}):
            raise UserError(f"a rule compares {fact!r} with {op} twice")
        by_fact[fact][op] = value
    parts = []
    for fact in FACTS:
        ops = by_fact.get(fact)
        if ops is None:
            continue
        if fact == "days":
            parts.append(_days_words(ops))
        elif set(ops) != {"="}:
            raise UserError(f"{fact} is compared in a way the reader has no words for ({sorted(ops)}); it reads =")
        elif fact == "flex":
            if not isinstance(ops["="], bool):
                raise UserError(f"flex must be true or false, got {ops['=']!r}")
            parts.append("flexible fare" if ops["="] else "standard fare")
        else:
            parts.append(_WORDS[fact].format(ops["="]))
    if not parts:
        raise UserError("a rule has an empty condition")
    return ", ".join(parts)


def rule_line(rule: Rule) -> str:
    if rule.outcome not in pc.OUTCOMES:
        raise UserError(f"rule {rule.rid} has the outcome {rule.outcome!r}")
    return f"- {rule.rid}: {condition_words(rule.triples)}: {rule.outcome}"


def case_sentence(facts: dict) -> str:
    """The case in one sentence, with the words of the rules."""
    for fact in FACTS:
        if fact not in facts:
            raise UserError(f"the case has no value for {fact!r}")
        value = facts[fact]
        if fact == "flex":
            if not isinstance(value, bool):
                raise UserError(f"flex must be true or false, got {value!r}")
        elif isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise UserError(f"{fact} must be a whole number of 0 or more, got {value!r}")
    return "The case: " + condition_words([(f, "=", facts[f]) for f in FACTS]) + "."


# --- ground truth --------------------------------------------------------------------------------

def decide(rules: Sequence[Rule], facts: dict) -> tuple[str, str]:
    """(outcome, rule id) of the first listed rule whose whole condition holds."""
    for rule in rules:
        if all(_OPS[op](facts[fact], value) for fact, op, value in rule.triples):
            return rule.outcome, rule.rid
    raise UserError(f"no rule applies to {facts}")


def z3_outcome(nb: LongNotebook, facts: dict) -> str:
    """The outcome under the notebook's `outcome_fn` (first rule that applies wins), with the facts filled in."""
    z3 = _z3()
    expr = nb.outcome_fn(nb.z3_rules)
    subs = [(nb.sym[k], z3.BoolVal(facts[k]) if k == "flex" else z3.IntVal(facts[k])) for k in FACTS]
    value = z3.simplify(z3.substitute(expr, *subs)).as_long()
    names = {v: k for k, v in nb.rank.items()}
    return names[value]


def last_rule_never_decides(nb: LongNotebook) -> bool:
    """Z3: over every case inside the bounds, dropping the last rule leaves every outcome unchanged."""
    z3 = _z3()
    s = z3.Solver()
    s.add(*nb.bounds, nb.outcome_fn(nb.z3_rules) != nb.outcome_fn(nb.z3_rules[:-1]))
    return s.check() == z3.unsat


def last_rule_overlaps(nb: LongNotebook) -> list[tuple[str, str]]:
    """(id, outcome) of every earlier rule that some case inside the bounds fits together with the last rule."""
    z3 = _z3()
    last = nb.z3_rules[-1][1]
    found = []
    for rule, (_, cond, _) in zip(nb.rules[:-1], nb.z3_rules[:-1]):
        s = z3.Solver()
        s.add(cond, last, *nb.bounds)
        if s.check() == z3.sat:
            found.append((rule.rid, rule.outcome))
    return found


def verify_with_solver(nb: LongNotebook, cases: list[dict]) -> None:
    for c in cases:
        facts = {k: c[k] for k in FACTS}
        got = z3_outcome(nb, facts)
        if got != c["plain"]:
            raise UserError(f"case {c['id']} {facts}: the Python first-match says {c['plain']!r}, Z3 under the notebook's order says {got!r}")


# --- the cases -----------------------------------------------------------------------------------

def _fixed_by_rule(rule: Rule, ranges: dict[str, tuple[int, int]]) -> dict:
    """What a rule pins: an exact value, or the (low, high) it allows."""
    eq, lo, hi = {}, {}, {}
    for fact, op, value in rule.triples:
        {"=": eq, ">=": lo, "<=": hi}[op][fact] = value
    fixed: dict = dict(eq)
    for fact in set(lo) | set(hi):
        fixed[fact] = (lo.get(fact, ranges[fact][0]), hi.get(fact, ranges[fact][1]))
    return fixed


def build_cases(nb: LongNotebook, seed: int = m.SEED) -> list[dict]:
    """The 100 cases, verified against nothing yet: 48 rule cells, 24 band edges, G49 and its near misses, 20 uniform; shuffled."""
    rng = random.Random(seed)
    cell_rules, extra = nb.rules[:-1], nb.rules[-1]
    seen: set[tuple] = set()
    rows: list[dict] = []

    def add(source: str, fixed: dict) -> None:
        for _ in range(1000):
            facts = {}
            for fact in FACTS:
                if fact in fixed and not isinstance(fixed[fact], tuple):
                    facts[fact] = fixed[fact]
                elif fact in fixed:
                    facts[fact] = rng.randint(*fixed[fact])
                elif fact == "flex":
                    facts[fact] = rng.random() < 0.5
                else:
                    facts[fact] = rng.randint(*nb.ranges[fact])
            key = tuple(facts[k] for k in FACTS)
            if key not in seen:
                seen.add(key)
                rows.append(dict(facts, source=source))
                return
        raise UserError(f"could not draw a new {source} case in 1000 tries")

    for rule in cell_rules:
        add("rule-cell", _fixed_by_rule(rule, nb.ranges))
    fixed_cells = [_fixed_by_rule(rule, nb.ranges) for rule in cell_rules]
    bands = sorted({f["days"] for f in fixed_cells if isinstance(f.get("days"), tuple)})
    edges = sorted({hi for _, hi in bands[:-1]} | {lo for lo, _ in bands[1:]})     # 1, 2, 6, 7, 13, 14
    for day in edges:
        for _ in range(N_EDGE_EACH):
            add("band-edge", {"days": day})
    g49 = _fixed_by_rule(extra, nb.ranges)
    if any(isinstance(v, tuple) for v in g49.values()) or set(g49) != set(FACTS):
        raise UserError(f"the last rule {extra.rid} must pin every fact to one value; it pins {sorted(g49)}")
    add("g49-exact", g49)
    for fact, value in NEAR_MISS.items():
        if value == g49[fact]:
            raise UserError(f"the near-miss value for {fact} equals the one {extra.rid} fits")
        lo, hi = nb.ranges.get(fact, (None, None))
        if lo is not None and not lo <= value <= hi:
            raise UserError(f"the near-miss value {value} for {fact} is outside the notebook's bounds {lo}..{hi}")
        add("g49-near", dict(g49, **{fact: value}))
    for _ in range(N_UNIFORM):
        add("uniform", {})
    random.Random(seed).shuffle(rows)
    out = []
    for i, r in enumerate(rows):
        facts = {k: r[k] for k in FACTS}
        outcome, rid = decide(nb.rules, facts)
        out.append(dict(id=i, **facts, plain=outcome, rule=rid, source=r["source"], case_text=case_sentence(facts)))
    return out


# --- the prompt and the files --------------------------------------------------------------------

def render_prompt_template(nb: LongNotebook) -> str:
    """The prompt with `{case}` where the case sentence goes: the intro, one line per rule, the legend, the instruction."""
    lines = [INTRO, *[rule_line(r) for r in nb.rules], pc.LEGEND, "", "{case}", "", pc.INSTRUCTION]
    return "\n".join(lines) + "\n"


def cases_bytes(cases: list[dict]) -> bytes:
    return pc.cases_bytes(cases)


def build_all(notebook: Path = NOTEBOOK) -> dict[str, bytes]:
    """Every output file as bytes, built and verified, nothing written."""
    nb = load_long_notebook(notebook)
    bad = condition_mismatches(nb)
    if bad:
        raise UserError(f"the rules read from {notebook.name} do not rebuild its own conditions for: {', '.join(bad)}")
    cases = build_cases(nb)
    verify_with_solver(nb, cases)
    template = render_prompt_template(nb)
    cases_b = cases_bytes(cases)
    edges = sorted({c["days"] for c in cases if c["source"] == "band-edge"})
    meta = dict(
        seed=m.SEED, n_cases=len(cases), n_rules=len(nb.rules),
        sources={s: sum(c["source"] == s for c in cases) for s in dict.fromkeys(c["source"] for c in cases)},
        plain_outcomes={o: sum(c["plain"] == o for c in cases) for o in pc.OUTCOMES},
        rule_outcomes={o: sum(r.outcome == o for r in nb.rules) for o in pc.OUTCOMES},
        rules_deciding=len({c["rule"] for c in cases}), edge_days=edges,
        last_rule=nb.rules[-1].rid, last_rule_never_decides=last_rule_never_decides(nb),
        last_rule_overlaps=[list(x) for x in last_rule_overlaps(nb)],
        order="the first listed rule that applies decides (notebook 07, outcome_fn)",
        z3_agrees_on=len(cases), z3_version=nb.z3_version,
        cases_sha256=sha256_bytes(cases_b), prompt_sha256=sha256_bytes(template.encode()),
        notebook_sha256=sha256_bytes(notebook.read_bytes()), notebook=notebook.name,
    )
    return {CASES_FILE: cases_b, PROMPT_FILE: template.encode(), META_FILE: (json.dumps(meta, indent=2) + "\n").encode()}


def write_all(files: dict[str, bytes], out: Path = OUT_DIR) -> None:
    pc.write_all(files, out)


def check_all(files: dict[str, bytes], out: Path = OUT_DIR) -> list[str]:
    return pc.check_all(files, out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--notebook", type=Path, default=NOTEBOOK)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--check", action="store_true", help="rebuild in memory and compare with the files on disk; write nothing")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    try:
        files = build_all(args.notebook)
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
    meta = json.loads(files[META_FILE])
    print(f"wrote {args.out}: {meta['n_cases']} cases, {meta['n_rules']} rules, sources {meta['sources']}, "
          f"outcomes {meta['plain_outcomes']}", flush=True)
    print(f"{meta['rules_deciding']} rules decide at least one case; {meta['last_rule']} never decides: "
          f"{meta['last_rule_never_decides']}; it overlaps {meta['last_rule_overlaps']}", flush=True)
    print(f"Z3 agrees with the Python first-match on {meta['z3_agrees_on']}; cases sha256 {meta['cases_sha256'][:16]}, "
          f"prompt sha256 {meta['prompt_sha256'][:16]} ({time.perf_counter() - t0:.1f} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
