"""Flow loader, interpreter and validator (docs/workflow_authoring_plan.md, task 1.2).

A flow is one JSON object, the format an LLM is asked to write (protocol.md, "The flow schema"):

    {"start": "<node id>", "nodes": {"<node id>": <node>, ...}}

    check_verified  yes, no                          go to `yes` if the customer is verified, else to `no`
    branch          on, op, value, then, else        compare `days`, `flex` or `airline` with a constant
    outcome         value                            stop with "full", "partial" or "deny"
    escalate        (none)                           stop and hand the case to a person

`days` takes the operators < <= > >= == != and a whole number; `flex` and `airline` take == and true or false.
A key not listed for a type is ignored. A missing or ill-typed listed key is a validator failure. Only
`check_verified` reads `verified`.

The state domain is days 0 to 365 x flex x airline x verified = 2,928 states, so every check below can be
exhaustive. The reference is `gate.refund_outcome` for a verified customer and "escalate" for an unverified one.

No model, no network and no torch is used here. Running a flow is a handful of dictionary lookups per state.

    run(flow, state)           -> Run(outcome, trace)   the interpreter
    validate(flow)             -> dict                  the validator (a report, never an exception)
    compare(flow, states)      -> dict                  the flow against the reference on every state given
    mutate_threshold(flow, id) -> dict                  a copy with one days threshold moved, for the mutation check
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, NamedTuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # data/results/25_workflow_authoring -> repo root
sys.path.insert(0, str(ROOT))
import gate  # noqa: E402

DAYS_MIN, DAYS_MAX = gate.DAYS_MIN, gate.DAYS_MAX
OUTCOMES = ("full", "partial", "deny")
NODE_TYPES = ("check_verified", "branch", "outcome", "escalate")
DAYS_OPS = ("<", "<=", ">", ">=", "==", "!=")
BRANCH_FIELDS = ("days", "flex", "airline")


class FlowError(ValueError):
    """A flow cannot be loaded or run. The message names the node and the key when there is one."""


class State(NamedTuple):
    days: int
    flex: bool
    airline: bool
    verified: bool


class Run(NamedTuple):
    outcome: str  # "full", "partial", "deny" or "escalate"
    trace: list[str]  # the node ids visited, the terminal node last


# nested loops, `days` outermost, each boolean false before true: the order protocol.md fixes
DOMAIN = [State(d, f, a, v) for d in range(DAYS_MIN, DAYS_MAX + 1) for f in (False, True)
          for a in (False, True) for v in (False, True)]


def reference(state: State) -> str:
    """The policy function: the outcome the flow must give. "escalate" for an unverified customer."""
    if not state.verified:
        return "escalate"
    return gate.refund_outcome(state.days, state.flex, state.airline)


# ---------------------------------------------------------------- loader

def loads_flow(text: str) -> dict:
    """Parse flow text. Raises FlowError unless the text is a JSON object (the shape is checked by validate)."""
    try:
        value = json.loads(text)
    except (TypeError, ValueError) as exc:
        raise FlowError(f"not valid JSON: {exc}") from None
    if not isinstance(value, dict):
        raise FlowError(f"a flow must be a JSON object, got a JSON {type(value).__name__}")
    return value


def load_flow(path) -> dict:
    """Read a flow file. Raises FlowError naming the file if it is missing, unreadable or not a JSON object."""
    path = Path(path)
    try:
        text = path.read_text()
    except OSError as exc:
        raise FlowError(f"cannot read flow file {path}: {exc.strerror or exc}") from None
    try:
        return loads_flow(text)
    except FlowError as exc:
        raise FlowError(f"{path}: {exc}") from None


# ---------------------------------------------------------------- node rules (one source for validator and interpreter)

def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _node_errors(node_id: str, node: Any) -> list[str]:
    """What is wrong with one node's type and keys. Targets are checked for being strings here, for existence elsewhere."""
    where = f"node '{node_id}'"
    if not isinstance(node, dict):
        return [f"{where} must be an object, got {type(node).__name__}"]
    kind = node.get("type")
    if kind not in NODE_TYPES:
        return [f"{where} has type {kind!r}; the types are {', '.join(NODE_TYPES)}"]
    errors: list[str] = []

    def target(key):
        if not isinstance(node.get(key), str):
            errors.append(f"{where} ({kind}) needs the node id of '{key}' as a string, got {node.get(key)!r}")

    if kind == "check_verified":
        target("yes")
        target("no")
    elif kind == "branch":
        target("then")
        target("else")
        on, op, value = node.get("on"), node.get("op"), node.get("value")
        if on not in BRANCH_FIELDS:
            errors.append(f"{where} (branch) has on={on!r}; 'on' must be one of {', '.join(BRANCH_FIELDS)}")
        elif on == "days":
            if op not in DAYS_OPS:
                errors.append(f"{where} (branch on days) has op={op!r}; 'op' must be one of {' '.join(DAYS_OPS)}")
            if not _is_int(value):
                errors.append(f"{where} (branch on days) needs 'value' to be a whole number, got {value!r}")
        else:
            if op != "==":
                errors.append(f"{where} (branch on {on}) has op={op!r}; 'op' must be ==")
            if not isinstance(value, bool):
                errors.append(f"{where} (branch on {on}) needs 'value' to be true or false, got {value!r}")
    elif kind == "outcome":
        if node.get("value") not in OUTCOMES:
            errors.append(f"{where} (outcome) has value={node.get('value')!r}; 'value' must be one of "
                          f"{', '.join(OUTCOMES)} (use an escalate node to hand a case to a person)")
    return errors


def _successors(node: Any) -> list[str]:
    """The node ids a node points to, as far as they are readable."""
    if not isinstance(node, dict):
        return []
    keys = {"check_verified": ("yes", "no"), "branch": ("then", "else")}.get(node.get("type"), ())
    return [node[k] for k in keys if isinstance(node.get(k), str)]


def _compare(op: str, left: int, right: int) -> bool:
    return {"<": left < right, "<=": left <= right, ">": left > right,
            ">=": left >= right, "==": left == right, "!=": left != right}[op]


# ---------------------------------------------------------------- interpreter

def as_state(state: Any) -> State:
    """A State, or a mapping with the four fields, checked against the domain. Raises ValueError otherwise."""
    if isinstance(state, State):
        pass
    elif isinstance(state, Mapping):
        missing = [k for k in State._fields if k not in state]
        if missing:
            raise ValueError(f"state is missing {', '.join(missing)}")
        state = State(*(state[k] for k in State._fields))
    else:
        raise ValueError(f"state must be a State or a mapping, got {type(state).__name__}")
    if not _is_int(state.days) or not DAYS_MIN <= state.days <= DAYS_MAX:
        raise ValueError(f"days must be a whole number from {DAYS_MIN} to {DAYS_MAX}, got {state.days!r}")
    for name in ("flex", "airline", "verified"):
        if not isinstance(getattr(state, name), bool):
            raise ValueError(f"{name} must be true or false, got {getattr(state, name)!r}")
    return state


def run(flow: dict, state: Any) -> Run:
    """Run a flow on one state. Returns the outcome and the node ids visited.

    Raises ValueError for a state outside the domain and FlowError for a flow that cannot be followed (a node
    that does not exist, a malformed node, a cycle). It does not need validate() to have been called first.
    """
    state = as_state(state)
    nodes = flow.get("nodes") if isinstance(flow, dict) else None
    if not isinstance(nodes, dict) or not isinstance(flow.get("start"), str):
        raise FlowError("a flow needs a 'start' node id and a 'nodes' object")
    node_id = flow["start"]
    trace: list[str] = []
    for _ in range(len(nodes) + 1):
        if node_id not in nodes:
            raise FlowError(f"node '{node_id}' does not exist" + (f" (reached from '{trace[-1]}')" if trace else " (it is 'start')"))
        trace.append(node_id)
        node = nodes[node_id]
        errors = _node_errors(node_id, node)
        if errors:
            raise FlowError(errors[0])
        kind = node["type"]
        if kind == "outcome":
            return Run(node["value"], trace)
        if kind == "escalate":
            return Run("escalate", trace)
        if kind == "check_verified":
            node_id = node["yes"] if state.verified else node["no"]
        else:
            field = getattr(state, node["on"])
            hit = _compare(node["op"], field, node["value"]) if node["on"] == "days" else field == node["value"]
            node_id = node["then"] if hit else node["else"]
    raise FlowError(f"no terminal node after {len(nodes)} steps: the flow has a cycle (trace {trace[:8]}...)")


# ---------------------------------------------------------------- validator

def _cycle_errors(nodes: dict, start: str) -> list[str]:
    """Depth-first search from `start` for a cycle. Iterative, so a long chain cannot hit the recursion limit."""
    state: dict[str, int] = {}  # 1 on the current path, 2 finished
    path: list[str] = []
    stack = [(start, iter(_successors(nodes.get(start))))]
    state[start] = 1
    path.append(start)
    while stack:
        node_id, it = stack[-1]
        for nxt in it:
            if nxt not in nodes:
                continue  # a missing node is reported elsewhere
            if state.get(nxt) == 1:
                loop = path[path.index(nxt):] + [nxt]
                return [f"cycle: {' -> '.join(loop)}; every path must end in an outcome or escalate node"]
            if nxt not in state:
                state[nxt] = 1
                path.append(nxt)
                stack.append((nxt, iter(_successors(nodes.get(nxt)))))
                break
        else:
            state[node_id] = 2
            path.pop()
            stack.pop()
    return []


def _state_check(flow: dict, states: Iterable[State] = DOMAIN) -> tuple[list[str], int, int]:
    """Run every state. Returns (errors, states that reach a terminal node, unverified states that reach an outcome)."""
    errors: list[str] = []
    reaching = unverified_outcomes = 0
    never: list[State] = []
    first_leak = None
    total = 0
    for s in states:
        total += 1
        try:
            result = run(flow, s)
        except FlowError:
            never.append(s)
            continue
        reaching += 1
        if not s.verified and result.outcome != "escalate":
            unverified_outcomes += 1
            first_leak = first_leak or (s, result)
    if never:
        errors.append(f"{len(never)} of {total} states do not reach a terminal node; first: {never[0]._asdict()}")
    if unverified_outcomes:
        s, result = first_leak
        errors.append(f"{unverified_outcomes} states with verified false reach an outcome node; an unverified customer "
                      f"must be escalated. First: {s._asdict()} gives '{result.outcome}' via {result.trace}")
    return errors, reaching, unverified_outcomes


def validate(flow: Any) -> dict:
    """Check a flow. Returns a report; it never raises on a bad flow.

    {"ok": bool, "errors": [str], "warnings": [str], "states": 2928,
     "states_reaching_terminal": int | None, "unverified_reaching_outcome": int | None}

    The checks, in order: the flow has a `start` and `nodes`; every node has a known type and its listed keys
    (all nodes, reachable or not); every node id referenced exists; there is no cycle from `start`; then, only if
    those passed, every state is run: each must reach a terminal node and none with verified false may reach an
    outcome node. Every path from `start` ends in an outcome or escalate node because the references all exist,
    there is no cycle, and only those two types have no target. A node that `start` cannot reach is a warning.
    """
    report: dict = {"ok": False, "errors": [], "warnings": [], "states": len(DOMAIN),
                    "states_reaching_terminal": None, "unverified_reaching_outcome": None}
    errors: list[str] = report["errors"]
    if not isinstance(flow, dict):
        errors.append(f"a flow must be a JSON object, got {type(flow).__name__}")
        return report
    start, nodes = flow.get("start"), flow.get("nodes")
    if not isinstance(start, str):
        errors.append(f"'start' must be a node id (a string), got {start!r}")
    if not isinstance(nodes, dict) or not nodes:
        errors.append("'nodes' must be an object with at least one node")
    if errors:
        return report
    for node_id, node in nodes.items():
        errors.extend(_node_errors(node_id, node))
        for nxt in _successors(node):
            if nxt not in nodes:
                errors.append(f"node '{node_id}' points to '{nxt}', which does not exist")
    if start not in nodes:
        errors.append(f"'start' is '{start}', which is not a node")
    else:
        errors.extend(_cycle_errors(nodes, start))
        seen, todo = {start}, [start]
        while todo:
            for nxt in _successors(nodes[todo.pop()]):
                if nxt in nodes and nxt not in seen:
                    seen.add(nxt)
                    todo.append(nxt)
        for node_id in nodes:
            if node_id not in seen:
                report["warnings"].append(f"node '{node_id}' cannot be reached from 'start'")
    if not errors:
        state_errors, reaching, leaks = _state_check(flow)
        errors.extend(state_errors)
        report["states_reaching_terminal"], report["unverified_reaching_outcome"] = reaching, leaks
    report["ok"] = not errors
    return report


# ---------------------------------------------------------------- comparison and mutation

def compare(flow: Any, states: Iterable[State] = DOMAIN, limit: int = 10) -> dict:
    """Run the flow on every state given and count those where its outcome differs from the reference.

    A state on which the flow cannot be run counts as a disagreement (got None, with the error). Returns
    {"states": n, "disagreements": k, "first": [{"state", "expected", "got", "trace" | "error"}] (at most `limit`)}.
    """
    total = disagreements = 0
    first: list[dict] = []
    for s in states:
        total += 1
        expected = reference(s)
        try:
            result = run(flow, s)
            got, extra = result.outcome, {"trace": result.trace}
        except FlowError as exc:
            got, extra = None, {"error": str(exc)}
        if got != expected:
            disagreements += 1
            if len(first) < limit:
                first.append({"state": s._asdict(), "expected": expected, "got": got, **extra})
    return {"states": total, "disagreements": disagreements, "first": first}


def mutate_threshold(flow: dict, node_id: str, delta: int = 1) -> dict:
    """A deep copy of `flow` with the threshold of the days branch `node_id` moved by `delta`. The original is untouched."""
    node = flow.get("nodes", {}).get(node_id) if isinstance(flow, dict) else None
    if not isinstance(node, dict) or node.get("type") != "branch" or node.get("on") != "days" or not _is_int(node.get("value")):
        raise FlowError(f"node '{node_id}' is not a branch on days with a whole-number threshold, so it cannot be mutated")
    mutated = copy.deepcopy(flow)
    mutated["nodes"][node_id]["value"] += delta
    return mutated
