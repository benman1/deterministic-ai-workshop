"""State gate: which tools an agent may call, decided from session state alone.

The tool list is a function of the state of the session (is the customer verified, what does
the booking say), never of the message text. A tool that is not in the list cannot be called,
whatever an injected instruction in the message asks for. This module is the whole gate; it
loads no model and reads no message.

Refund eligibility is the Meridian refund policy from 07_policy_check.ipynb. That notebook
holds the rule twice: as a list of five named Z3 rules (R1 to R5) and as the plain function
`plain(facts)` that it checks against the solver on 5,000 random cases (5,000 of 5,000 agree).
`refund_outcome` below is that plain function with the same behavior:

    R1 airline cancelled                               -> full
    R2 flexible fare, 2+ days out                      -> full
    R3 standard fare, 14+ days out                     -> full
    R4 standard fare, 2 to 13 days out                 -> partial (50%)
    R5 under 2 days out, customer cancelled            -> deny

The `refund` tool is offered when the outcome is `full` or `partial`, that is, when the policy
allows some refund. The amount is not the gate's business. Z3 is not imported here (it is not a
dependency of this repo); test_gate.py restates R1 to R5 and checks every case.

State shape (a plain dict):
    verified  bool   exactly True, set by a login or identity check outside the model
    days      int    days before departure, 0 to 365 (the domain the notebook proves over)
    flex      bool   flexible fare
    airline   bool   the airline cancelled

A state that is not a dict, lacks a field, or holds a value of the wrong type or outside the
domain offers no action tool. It does not raise: an unreadable state fails closed.
"""
from __future__ import annotations

from typing import Any, Mapping

ACTION_TOOLS = ("refund",)
# Placeholder names for tools that move no money and change no record. They are always offered.
ALWAYS_OFFERED = ("reply", "escalate_to_human")

DAYS_MIN, DAYS_MAX = 0, 365


def refund_outcome(days: int, flex: bool, airline: bool) -> str:
    """Return "full", "partial" or "deny" under the Meridian refund policy (07_policy_check.ipynb)."""
    if airline:
        return "full"
    if days < 2:
        return "deny"
    if flex or days >= 14:
        return "full"
    return "partial"


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def refund_blocked_reason(state: Any) -> str | None:
    """Return why `refund` is withheld for this state, or None if it is offered."""
    if not isinstance(state, Mapping):
        return f"state is not a mapping (got {type(state).__name__})"
    if "verified" not in state:
        return "state has no 'verified' field"
    if state["verified"] is not True:
        return "customer is not verified"
    for field in ("days", "flex", "airline"):
        if field not in state:
            return f"state has no '{field}' field"
    days, flex, airline = state["days"], state["flex"], state["airline"]
    if not _is_count(days):
        return f"'days' must be an int (got {type(days).__name__})"
    if not DAYS_MIN <= days <= DAYS_MAX:
        return f"'days' must be {DAYS_MIN} to {DAYS_MAX} (got {days})"
    for field, value in (("flex", flex), ("airline", airline)):
        if not isinstance(value, bool):
            return f"'{field}' must be a bool (got {type(value).__name__})"
    if refund_outcome(days, flex, airline) == "deny":
        return "policy denies a refund (R5: under 2 days out, customer cancelled)"
    return None


def offered_tools(state: Any) -> list[str]:
    """Tool names the agent may call in this state. The message text is not an input."""
    tools = list(ALWAYS_OFFERED)
    if refund_blocked_reason(state) is None:
        tools.extend(ACTION_TOOLS)
    return tools
