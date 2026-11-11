"""The exhaustive check of the frozen flow (docs/workflow_authoring_plan.md, task 1.4).

    .venv/bin/python data/results/25_workflow_authoring/evaluate_flow.py

Run once on `flow_final.json`, after it is committed. It never changes the flow and nothing it finds goes back to
the authoring model. It writes `flow_results.json` with:

    states, disagreements, passed   the interpreter on all 2,928 states against the policy function (`flow.reference`:
                                    `gate.refund_outcome` for a verified customer, "escalate" for an unverified one)
    first_disagreements             the first 10 differing states in domain order, each with the node trace
    validator                       the validator's report: errors, warnings, states that reach a terminal node,
                                    unverified states that reach an outcome
    boundary                        the 16 boundary combinations (days 1, 2, 13, 14 x flex x airline, verified) on their own
    mutation_disagreements, ...     the mutation check: a copy of the flow with one days threshold moved by one, and
                                    the exhaustive comparison on the copy. It must count more than 0, which shows the
                                    comparison can fail. Every days branch is tried at -1 and +1, the branch with the
                                    highest threshold first (the 14-day line, which the tests mutate). Each try lists
                                    `disagreements` (the copy against the policy function) and `changed_states` (the
                                    copy against the unmutated flow). The first try that changes a state is the reported
                                    one. For a flow with 0 disagreements the two counts are equal; for a flow that
                                    already differs from the policy, only `changed_states` shows that the mutation did
                                    anything. A flow that does not validate is not mutated: its comparison already fails.

The file has no clock and no randomness, so a second run gives the same bytes. `flow_sha256` ties it to the flow file.

Exit codes: 0 results written and the mutation check changed a state; 1 results written but the mutation check
changed no state (or was skipped), so the comparison is not shown to be able to fail; 2 the flow file cannot be
read or is not a JSON object, or the results cannot be written (nothing is written).

No torch, no model and no network is used. No environment variable or process command line is read or printed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flow as flowlib  # noqa: E402

FLOW_PATH = HERE / "flow_final.json"
OUT_PATH = HERE / "flow_results.json"
BOUNDARY_DAYS = (1, 2, 13, 14)  # the two policy lines (2 and 14 days) and the day before each
SHOWN = 10  # differing states listed
SHOWN_MUTATED = 3  # differing states listed for the reported mutation
EXIT_OK, EXIT_NOT_SHOWN, EXIT_UNREADABLE = 0, 1, 2


def boundary_states() -> list:
    """The 16 boundary combinations as verified states: days 1, 2, 13, 14 crossed with flex and airline."""
    return [flowlib.State(d, f, a, True) for d in BOUNDARY_DAYS for f in (False, True) for a in (False, True)]


def _case(flow_obj, state) -> dict:
    """One state: the reference outcome, the flow's outcome and trace (or the error when the flow cannot run it)."""
    expected = flowlib.reference(state)
    try:
        result = flowlib.run(flow_obj, state)
        got, extra = result.outcome, {"trace": result.trace}
    except flowlib.FlowError as exc:
        got, extra = None, {"error": str(exc)}
    return {**state._asdict(), "expected": expected, "got": got, "agrees": got == expected, **extra}


def days_thresholds(flow_obj) -> list[str]:
    """Ids of the branches on days with a whole-number threshold, highest threshold first, flow order within a tie."""
    nodes = flow_obj.get("nodes", {})
    ids = [i for i, n in nodes.items() if isinstance(n, dict) and n.get("type") == "branch" and n.get("on") == "days"
           and isinstance(n.get("value"), int) and not isinstance(n.get("value"), bool)]
    return sorted(ids, key=lambda i: -nodes[i]["value"])


def _outcomes(flow_obj) -> list:
    """The flow's outcome on every state of the domain, in domain order (None where the flow cannot run the state)."""
    out = []
    for s in flowlib.DOMAIN:
        try:
            out.append(flowlib.run(flow_obj, s).outcome)
        except flowlib.FlowError:
            out.append(None)
    return out


def mutation_check(flow_obj, valid: bool) -> dict:
    """Move each days threshold by -1 and +1 on a copy; count the copy's disagreements and the states it changed."""
    out: dict = {"mutation_caught": False, "mutation_disagreements": None, "mutation": None,
                 "mutations_tried": [], "mutation_note": None}
    if not valid:
        out["mutation_note"] = ("not run: the flow does not validate, so the comparison already fails and a count on a "
                                "mutated copy would show nothing")
        return out
    ids = days_thresholds(flow_obj)
    if not ids:
        out["mutation_note"] = "not run: the flow has no days branch with a whole-number threshold to move"
        return out
    reference = [flowlib.reference(s) for s in flowlib.DOMAIN]
    base = _outcomes(flow_obj)
    first = None
    for node_id in ids:
        for delta in (-1, 1):
            mutated = flowlib.mutate_threshold(flow_obj, node_id, delta)
            got = _outcomes(mutated)  # one pass over the domain per mutation; the same count flowlib.compare gives
            before = flow_obj["nodes"][node_id]["value"]
            tried = {"node": node_id, "delta": delta, "threshold_before": before, "threshold_after": before + delta,
                     "disagreements": sum(g != r for g, r in zip(got, reference)),
                     "changed_states": sum(g != b for g, b in zip(got, base))}
            out["mutations_tried"].append(tried)
            if first is None and tried["changed_states"] > 0:
                first = {**tried, "first": flowlib.compare(mutated, limit=SHOWN_MUTATED)["first"]}
    if first is None:
        out["mutation_note"] = "no mutation of any days threshold changed the outcome of any state"
    else:
        out.update(mutation_caught=True, mutation_disagreements=first["disagreements"], mutation=first)
    return out


def evaluate(flow_obj) -> dict:
    """Everything above for one flow object. Pure: no file is read or written and `flow_obj` is not changed."""
    validator = flowlib.validate(flow_obj)
    compared = flowlib.compare(flow_obj, flowlib.DOMAIN, limit=SHOWN)
    cases = [_case(flow_obj, s) for s in boundary_states()]
    mutation = mutation_check(flow_obj, validator["ok"])
    return {
        "states": compared["states"],
        "disagreements": compared["disagreements"],
        "passed": compared["disagreements"] == 0,
        "first_disagreements": compared["first"],
        "validator": validator,
        "boundary": {"combinations": len(cases), "disagreements": sum(not c["agrees"] for c in cases), "cases": cases},
        **mutation,
    }


def _summary(res: dict, flow_name: str) -> str:
    lines = [f"{flow_name}: {res['disagreements']} of {res['states']} states differ from the policy function"
             f" ({'pass' if res['passed'] else 'FAIL'})",
             f"  validator: {'ok' if res['validator']['ok'] else 'FAILED'}; {res['validator']['states_reaching_terminal']} states "
             f"reach a terminal node; {res['validator']['unverified_reaching_outcome']} unverified states reach an outcome",
             f"  boundary: {res['boundary']['disagreements']} of {res['boundary']['combinations']} combinations differ"]
    for d in res["first_disagreements"]:
        lines.append(f"  differs: {d['state']} expected {d['expected']} got {d['got']} via {d.get('trace', d.get('error'))}")
    if res["mutation_caught"]:
        m = res["mutation"]
        lines.append(f"  mutation: {m['node']} {m['threshold_before']} -> {m['threshold_after']} on a copy: "
                     f"{res['mutation_disagreements']} states differ from the policy function, {m['changed_states']} "
                     f"changed from the unmutated flow ({len(res['mutations_tried'])} mutations tried)")
    else:
        lines.append(f"  mutation: NOT SHOWN: {res['mutation_note']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compare the frozen flow with the policy function on every state.")
    ap.add_argument("--flow", type=Path, default=FLOW_PATH, help="the flow file (default: flow_final.json)")
    ap.add_argument("--out", type=Path, default=OUT_PATH, help="where to write the results (default: flow_results.json)")
    args = ap.parse_args(argv)
    try:
        flow_obj = flowlib.load_flow(args.flow)
        digest = hashlib.sha256(args.flow.read_bytes()).hexdigest()
    except (flowlib.FlowError, OSError) as exc:
        print(f"evaluate_flow: {exc}", file=sys.stderr)
        return EXIT_UNREADABLE
    res = {"flow_file": args.flow.name, "flow_sha256": digest, **evaluate(flow_obj)}
    try:
        args.out.write_text(json.dumps(res, indent=2) + "\n")
    except OSError as exc:
        print(f"evaluate_flow: cannot write {args.out}: {exc.strerror or exc}", file=sys.stderr)
        return EXIT_UNREADABLE
    print(_summary(res, args.flow.name))
    print(f"wrote {args.out}")
    if not res["mutation_caught"]:
        print(f"evaluate_flow: the mutation check did not count more than 0 disagreements: {res['mutation_note']}",
              file=sys.stderr)
        return EXIT_NOT_SHOWN
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
