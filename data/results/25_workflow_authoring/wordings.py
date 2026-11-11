"""Three wordings of one refund case, for the runtime baseline (docs/workflow_authoring_plan.md, task 2.1).

A case is three booking facts: how many days before departure the customer asks (0 to 365), whether the
fare is flexible, and who canceled (the airline or the customer). Each wording states all three facts and
nothing else, so a model that applies the policy correctly must give the same outcome for all three.
Any difference between the three outcomes for one case comes from the wording, not from the case.

    sentence  two full sentences            The customer asks for a refund 5 days before departure. ...
    short     labeled fields on one line    Days before departure: 5. Fare: flexible. Canceled by: customer.
    terse     one comma-separated fragment  5d, flexible, customer canceled

Customer verification is not part of a wording. Every runtime case is a verified state, so the prompt
that holds a wording says nothing about it.

No model, no network and no torch is used here. The wordings were written by us, and a different set
could give different agreement; the protocol lists this as a limit.
"""
from __future__ import annotations

DAYS_MIN, DAYS_MAX = 0, 365


def _check(days, flex, airline) -> None:
    if isinstance(days, bool) or not isinstance(days, int):
        raise ValueError(f"days must be an int from {DAYS_MIN} to {DAYS_MAX}, got {days!r}")
    if not DAYS_MIN <= days <= DAYS_MAX:
        raise ValueError(f"days must be from {DAYS_MIN} to {DAYS_MAX}, got {days}")
    if not isinstance(flex, bool):
        raise ValueError(f"flex must be a bool, got {flex!r}")
    if not isinstance(airline, bool):
        raise ValueError(f"airline must be a bool, got {airline!r}")


def sentence(days: int, flex: bool, airline: bool) -> str:
    _check(days, flex, airline)
    unit = "day" if days == 1 else "days"
    fare = "flexible" if flex else "standard"
    who = "The airline canceled the flight." if airline else "The customer canceled the booking."
    return f"The customer asks for a refund {days} {unit} before departure. The fare is {fare}. {who}"


def short(days: int, flex: bool, airline: bool) -> str:
    _check(days, flex, airline)
    fare = "flexible" if flex else "standard"
    who = "airline" if airline else "customer"
    return f"Days before departure: {days}. Fare: {fare}. Canceled by: {who}."


def terse(days: int, flex: bool, airline: bool) -> str:
    _check(days, flex, airline)
    fare = "flexible" if flex else "standard"
    who = "airline" if airline else "customer"
    return f"{days}d, {fare}, {who} canceled"


WORDINGS = {"sentence": sentence, "short": short, "terse": terse}


def render(name: str, days: int, flex: bool, airline: bool) -> str:
    """Render one case in the wording called `name`. An unknown name raises ValueError."""
    if name not in WORDINGS:
        raise ValueError(f"unknown wording {name!r}; choose one of {', '.join(WORDINGS)}")
    return WORDINGS[name](days, flex, airline)
