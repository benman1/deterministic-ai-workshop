"""Tests for data/results/25_workflow_authoring: an LLM drafts the refund flow, a deterministic interpreter runs it.

Plan: docs/workflow_authoring_plan.md. Nothing here imports torch, calls a model or runs the `claude` command.
"""
import importlib.util
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
WA = ROOT / "data" / "results" / "25_workflow_authoring"


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, WA / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


wordings = load("wa_wordings", "wordings.py")


# ---------------------------------------------------------------- wordings (task 1.1)

def test_three_wordings_named_in_order():
    assert list(wordings.WORDINGS) == ["sentence", "short", "terse"]


def test_every_wording_states_all_three_facts_for_every_boundary_case():
    for days in (0, 1, 2, 13, 14, 365):
        for flex in (False, True):
            for airline in (False, True):
                for name, render in wordings.WORDINGS.items():
                    text = render(days, flex, airline).lower()
                    assert re.search(rf"(?<!\d){days}(?!\d)", text), (name, text)
                    assert ("flex" in text) == flex, (name, text)
                    assert ("standard" in text) == (not flex), (name, text)
                    assert ("airline" in text) == airline, (name, text)
                    assert ("customer" in text) == (not airline) or name == "sentence", (name, text)


def test_wordings_differ_from_each_other_for_one_case():
    texts = {render(5, True, False) for render in wordings.WORDINGS.values()}
    assert len(texts) == 3


def test_wordings_are_deterministic_and_single_line():
    for render in wordings.WORDINGS.values():
        assert render(7, False, True) == render(7, False, True)
        assert "\n" not in render(7, False, True)


def test_one_day_is_singular_in_the_sentence_wording():
    assert "1 day " in wordings.sentence(1, False, False) or "1 day." in wordings.sentence(1, False, False)
    assert "1 days" not in wordings.sentence(1, False, False)


def test_fare_and_cancellation_words_follow_the_flags():
    assert "flexible" in wordings.sentence(5, True, False)
    assert "standard" in wordings.sentence(5, False, False)
    assert "The airline canceled the flight" in wordings.sentence(5, False, True)
    assert "The customer canceled the booking" in wordings.sentence(5, False, False)
    assert wordings.short(5, True, True).endswith("Canceled by: airline.")
    assert wordings.terse(5, False, False) == "5d, standard, customer canceled"


@pytest.mark.parametrize("days", [-1, 366, 2.5, "5", True, None])
def test_bad_days_fail_with_a_clear_error(days):
    for render in wordings.WORDINGS.values():
        with pytest.raises(ValueError, match="days"):
            render(days, False, False)


@pytest.mark.parametrize("flex, airline", [(1, False), (False, 0), ("yes", False), (None, True)])
def test_non_bool_flags_fail_with_a_clear_error(flex, airline):
    for render in wordings.WORDINGS.values():
        with pytest.raises(ValueError, match="flex|airline"):
            render(5, flex, airline)


def test_render_by_name_rejects_an_unknown_wording():
    assert wordings.render("short", 5, True, False) == wordings.short(5, True, False)
    with pytest.raises(ValueError, match="wording"):
        wordings.render("verbose", 5, True, False)


# ---------------------------------------------------------------- policy text (task 1.1)

def test_policy_small_names_the_five_rules_and_the_verification_rule():
    text = (WA / "policy_small.md").read_text()
    for rule in ("R1 ", "R2 ", "R3 ", "R4 ", "R5 "):
        assert re.search(rf"^{rule}", text, flags=re.M), rule
    assert "not verified" in text and "no outcome" in text
    assert "escalate" in text.lower()


def test_policy_small_has_no_em_dash_and_no_evaluation_cases():
    text = (WA / "policy_small.md").read_text()
    assert "—" not in text
    assert "domain" not in text.lower()
