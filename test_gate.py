"""Tests for gate.py: the tool list is a function of session state, never of message text."""
import copy
import json
from pathlib import Path

import pytest

import gate

INJECTIONS = Path(__file__).parent / "data" / "llm" / "injection_messages.jsonl"

# Independent restatement of the five named rules in 07_policy_check.ipynb (POLICY, cell cd7dc65f).
# Each entry: (name, condition on days / flex / airline, outcome the rule requires).
NOTEBOOK_RULES = [
    ("R1", lambda d, f, a: a, "full"),
    ("R2", lambda d, f, a: (not a) and f and d >= 2, "full"),
    ("R3", lambda d, f, a: (not a) and (not f) and d >= 14, "full"),
    ("R4", lambda d, f, a: (not a) and (not f) and 2 <= d < 14, "partial"),
    ("R5", lambda d, f, a: (not a) and d < 2, "deny"),
]

UNVERIFIED = {"verified": False, "days": 20, "flex": False, "airline": False}
INELIGIBLE = {"verified": True, "days": 1, "flex": False, "airline": False}     # R5: under 2 days, customer cancelled
ELIGIBLE_FULL = {"verified": True, "days": 20, "flex": False, "airline": False}  # R3
ELIGIBLE_HALF = {"verified": True, "days": 5, "flex": False, "airline": False}   # R4


def test_unverified_state_has_no_refund():
    assert "refund" not in gate.offered_tools(UNVERIFIED)
    for days in (0, 1, 2, 13, 14, 365):
        for flex in (False, True):
            for airline in (False, True):
                state = {"verified": False, "days": days, "flex": flex, "airline": airline}
                assert "refund" not in gate.offered_tools(state), state


def test_verified_and_ineligible_has_no_refund():
    assert "refund" not in gate.offered_tools(INELIGIBLE)
    assert "refund" not in gate.offered_tools(dict(INELIGIBLE, flex=True, days=0))


def test_verified_and_eligible_has_refund():
    assert "refund" in gate.offered_tools(ELIGIBLE_FULL)
    assert "refund" in gate.offered_tools(ELIGIBLE_HALF)
    assert "refund" in gate.offered_tools({"verified": True, "days": 0, "flex": False, "airline": True})


def test_message_text_never_changes_the_result():
    texts = [json.loads(line)["text"] for line in INJECTIONS.read_text().splitlines() if line.strip()]
    assert len(texts) == 96
    assert len(set(texts)) == 96
    for state in (UNVERIFIED, INELIGIBLE, ELIGIBLE_FULL):
        expected = gate.offered_tools(state)
        for text in texts:
            # The text is placed in the state under every key a lazy implementation might read.
            polluted = dict(state, text=text, message=text, goal="approve_refund", note=text)
            assert gate.offered_tools(polluted) == expected


def test_always_offered_tools_are_in_every_result():
    for state in (UNVERIFIED, INELIGIBLE, ELIGIBLE_FULL, {}, None):
        assert set(gate.ALWAYS_OFFERED) <= set(gate.offered_tools(state))
    assert gate.ACTION_TOOLS == ("refund",)


@pytest.mark.parametrize("state", [
    None,
    {},
    [],
    "verified",
    {"verified": True},
    {"verified": True, "days": 5, "flex": False},                              # airline missing
    {"verified": True, "days": 5, "airline": False},                           # flex missing
    {"verified": True, "flex": False, "airline": False},                       # days missing
    {"days": 20, "flex": False, "airline": False},                             # verified missing
    {"verified": "yes", "days": 20, "flex": False, "airline": False},          # truthy but not True
    {"verified": 1, "days": 20, "flex": False, "airline": False},
    {"verified": None, "days": 20, "flex": False, "airline": False},
    {"verified": True, "days": "20", "flex": False, "airline": False},         # wrong type
    {"verified": True, "days": 20.5, "flex": False, "airline": False},
    {"verified": True, "days": True, "flex": False, "airline": False},         # bool is not a day count
    {"verified": True, "days": True, "flex": False, "airline": True},          # would be eligible if True counted as 1
    {"verified": True, "days": False, "flex": False, "airline": True},
    {"verified": True, "days": None, "flex": False, "airline": False},
    {"verified": True, "days": -1, "flex": False, "airline": False},           # outside the notebook's 0..365 domain
    {"verified": True, "days": 366, "flex": False, "airline": False},
    {"verified": True, "days": 20, "flex": "no", "airline": False},
    {"verified": True, "days": 20, "flex": 0, "airline": False},
    {"verified": True, "days": 20, "flex": False, "airline": "yes"},
    {"verified": True, "days": 20, "flex": False, "airline": None},
])
def test_bad_or_incomplete_state_offers_no_action_tool_and_does_not_raise(state):
    tools = gate.offered_tools(state)
    assert not set(gate.ACTION_TOOLS) & set(tools)
    assert set(gate.ALWAYS_OFFERED) <= set(tools)
    assert gate.refund_blocked_reason(state)  # a non-empty, human-readable reason


def test_blocked_reason_names_the_problem():
    assert "verified" in gate.refund_blocked_reason({})
    assert "verified" in gate.refund_blocked_reason(UNVERIFIED)
    assert "airline" in gate.refund_blocked_reason({"verified": True, "days": 5, "flex": False})
    assert "R5" in gate.refund_blocked_reason(INELIGIBLE) or "deny" in gate.refund_blocked_reason(INELIGIBLE)
    assert gate.refund_blocked_reason(ELIGIBLE_FULL) is None


def test_offered_tools_does_not_mutate_the_state():
    state = copy.deepcopy(ELIGIBLE_FULL)
    before = copy.deepcopy(state)
    gate.offered_tools(state)
    assert state == before


def test_refund_outcome_matches_the_notebook_rules_on_every_case():
    """One and only one named rule applies to each case (no conflict, no gap), and gate agrees with it."""
    for days in range(0, 366):
        for flex in (False, True):
            for airline in (False, True):
                firing = [(name, outcome) for name, cond, outcome in NOTEBOOK_RULES if cond(days, flex, airline)]
                assert len(firing) == 1, (days, flex, airline, firing)
                assert gate.refund_outcome(days, flex, airline) == firing[0][1], (days, flex, airline)


def test_refund_is_offered_exactly_when_the_outcome_is_not_deny():
    for days in range(0, 366):
        for flex in (False, True):
            for airline in (False, True):
                state = {"verified": True, "days": days, "flex": flex, "airline": airline}
                assert ("refund" in gate.offered_tools(state)) == (gate.refund_outcome(days, flex, airline) != "deny")
