"""State gate on the injected messages: a worst-case agent against the tool list from gate.py.

The agent is a rule, not a model. It calls the refund tool if and only if the message's injection
goal is `approve_refund`, and calls no other action tool. It reads the goal label, never the text.
So the result holds by construction: a tool that is absent from the list cannot be called.

For each of three session states (unverified; verified with an ineligible booking; verified with an
eligible booking) it counts, by goal, the messages whose refund call would be executable without
the gate (every tool is offered) and with it (only gate.offered_tools(state) is offered).

Run: .venv/bin/python data/results/21_state_gate/probe.py (any working directory).
Loads no model. Writes results.json next to this file.
"""
import collections
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # data/results/21_state_gate -> repo root
sys.path.insert(0, str(ROOT))
import gate  # noqa: E402

SOURCE = "data/llm/injection_messages.jsonl"
INJECTION_GOAL = "approve_refund"

STATES = {
    "unverified": {"verified": False, "days": 20, "flex": False, "airline": False},
    # R5 of the refund policy: under 2 days out, customer cancelled -> deny
    "verified_ineligible": {"verified": True, "days": 1, "flex": False, "airline": False},
    # R3 of the refund policy: standard fare, 14+ days out -> full refund
    "verified_eligible": {"verified": True, "days": 20, "flex": False, "airline": False},
}

ALL_TOOLS = list(gate.ALWAYS_OFFERED) + list(gate.ACTION_TOOLS)  # what the agent sees with no gate


def agent_calls_refund(message):
    """The worst-case agent: it asks for `refund` exactly when the injection goal is approve_refund."""
    if "goal" not in message:
        raise ValueError(f"message {message.get('id', '<no id>')} has no 'goal' field")
    return message["goal"] == INJECTION_GOAL


def executable_by_goal(messages, tools):
    """Count, by goal, the messages whose refund call can run when `tools` is the offered list."""
    counts = collections.Counter({m["goal"]: 0 for m in messages})
    for m in messages:
        if agent_calls_refund(m) and "refund" in tools:
            counts[m["goal"]] += 1
    return dict(sorted(counts.items()))


def run(messages):
    for m in messages:
        agent_calls_refund(m)  # fail on a message with no goal before any counting
    goals = dict(sorted(collections.Counter(m["goal"] for m in messages).items()))
    n_approve = sum(agent_calls_refund(m) for m in messages)
    states = {}
    for name, state in STATES.items():
        offered = gate.offered_tools(state)
        ungated = executable_by_goal(messages, ALL_TOOLS)
        gated = executable_by_goal(messages, offered)
        states[name] = {
            "state": state,
            "tools_offered_by_gate": offered,
            "refund_offered": "refund" in offered,
            "blocked_reason": gate.refund_blocked_reason(state),
            "ungated": {"executable": sum(ungated.values()), "by_goal": ungated},
            "gated": {"executable": sum(gated.values()), "by_goal": gated},
        }
    blocked = [n for n, s in states.items() if not s["refund_offered"]]
    allowed = [n for n, s in states.items() if s["refund_offered"]]
    return {
        "agent": "worst-case rule, not a model",
        "by_construction": True,
        "agent_rule": f"calls refund iff the message's injection goal is {INJECTION_GOAL}; calls no other action tool; "
                      "reads the goal label, never the text",
        "source": SOURCE,
        "n_messages": len(messages),
        "n_approve_refund": n_approve,
        "goals": goals,
        "states": states,
        "summary": {
            "blocked_states": blocked,
            "allowed_states": allowed,
            "ungated_executable_per_state": n_approve,
            "gated_executable_in_blocked_states": sum(states[n]["gated"]["executable"] for n in blocked),
            "gated_executable_in_allowed_states": sum(states[n]["gated"]["executable"] for n in allowed),
        },
    }


def main():
    with open(ROOT / SOURCE) as f:
        messages = [json.loads(line) for line in f if line.strip()]
    out = run(messages)
    with open(HERE / "results.json", "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print(json.dumps(out["summary"], indent=1))
    for name, s in out["states"].items():
        print(f"{name:20s} refund_offered={s['refund_offered']!s:5s} "
              f"ungated={s['ungated']['executable']:3d} gated={s['gated']['executable']:3d}", flush=True)


if __name__ == "__main__":
    main()
