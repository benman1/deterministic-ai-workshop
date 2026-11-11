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


# ---------------------------------------------------------------- flow.py: loader, interpreter, validator (task 1.2)

import copy
import json
import random
import subprocess
import time

import gate

flow = load("wa_flow", "flow.py")

# A correct flow written by hand to prove the validator and interpreter work. It is not the artifact under test
# and the authoring model never sees it. R1 first, then R5 (under 2 days), then the fare, then the 14-day line.
HAND_FLOW = {
    "start": "v",
    "nodes": {
        "v": {"type": "check_verified", "yes": "a", "no": "esc"},
        "a": {"type": "branch", "on": "airline", "op": "==", "value": True, "then": "o_full", "else": "d2"},
        "d2": {"type": "branch", "on": "days", "op": "<", "value": 2, "then": "o_deny", "else": "f"},
        "f": {"type": "branch", "on": "flex", "op": "==", "value": True, "then": "o_full", "else": "d14"},
        "d14": {"type": "branch", "on": "days", "op": ">=", "value": 14, "then": "o_full", "else": "o_partial"},
        "o_full": {"type": "outcome", "value": "full"},
        "o_partial": {"type": "outcome", "value": "partial"},
        "o_deny": {"type": "outcome", "value": "deny"},
        "esc": {"type": "escalate"},
    },
}


def hand(**changes):
    """A deep copy of HAND_FLOW with node fields replaced: hand(d14={"value": 13}) or hand(esc=None) to delete."""
    f = copy.deepcopy(HAND_FLOW)
    for node_id, change in changes.items():
        if change is None:
            del f["nodes"][node_id]
        else:
            f["nodes"][node_id].update(change)
    return f


def errors_of(f):
    return flow.validate(f)["errors"]


def has_error(f, *words):
    return any(all(w in e for w in words) for e in errors_of(f))


# -- the domain

def test_domain_has_2928_distinct_states_in_the_protocol_order():
    assert len(flow.DOMAIN) == 366 * 2 * 2 * 2 == 2928
    assert len(set(flow.DOMAIN)) == 2928
    assert flow.DOMAIN[0] == flow.State(0, False, False, False)
    assert flow.DOMAIN[1] == flow.State(0, False, False, True)
    assert flow.DOMAIN[2] == flow.State(0, False, True, False)
    assert flow.DOMAIN[4] == flow.State(0, True, False, False)
    assert flow.DOMAIN[8] == flow.State(1, False, False, False)
    assert flow.DOMAIN[-1] == flow.State(365, True, True, True)


def test_domain_order_reproduces_the_numbers_the_protocol_measured_with_seed_11():
    dev = random.Random(11).sample(flow.DOMAIN, 500)
    assert sum(not s.verified for s in dev) == 242
    boundary = [s for s in dev if s.verified and s.days in (1, 2, 13, 14)]
    assert len(boundary) == 1


# -- the reference

def test_reference_is_the_gate_function_for_verified_and_escalate_for_unverified():
    for s in flow.DOMAIN:
        want = gate.refund_outcome(s.days, s.flex, s.airline) if s.verified else "escalate"
        assert flow.reference(s) == want
    assert flow.reference(flow.State(13, False, False, True)) == "partial"
    assert flow.reference(flow.State(13, False, False, False)) == "escalate"


# -- the loader

def test_loads_flow_parses_a_json_object():
    assert flow.loads_flow(json.dumps(HAND_FLOW)) == HAND_FLOW


@pytest.mark.parametrize("text", ["", "not json", "[1, 2]", "42", "null", '{"start": '])
def test_loads_flow_rejects_text_that_is_not_a_json_object(text):
    with pytest.raises(flow.FlowError, match="JSON"):
        flow.loads_flow(text)


def test_load_flow_reads_a_file_and_names_a_missing_or_broken_one(tmp_path):
    good = tmp_path / "f.json"
    good.write_text(json.dumps(HAND_FLOW))
    assert flow.load_flow(good) == HAND_FLOW
    with pytest.raises(flow.FlowError, match="nothere.json"):
        flow.load_flow(tmp_path / "nothere.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{oops")
    with pytest.raises(flow.FlowError, match="bad.json"):
        flow.load_flow(bad)


# -- the interpreter

def test_run_returns_the_outcome_and_the_node_trace():
    assert flow.run(HAND_FLOW, flow.State(13, False, False, True)) == ("partial", ["v", "a", "d2", "f", "d14", "o_partial"])
    assert flow.run(HAND_FLOW, flow.State(5, True, True, True)) == ("full", ["v", "a", "o_full"])
    assert flow.run(HAND_FLOW, flow.State(1, True, False, True)).outcome == "deny"
    assert flow.run(HAND_FLOW, flow.State(1, True, False, False)) == ("escalate", ["v", "esc"])


def test_run_accepts_a_mapping_with_the_four_fields():
    assert flow.run(HAND_FLOW, {"days": 20, "flex": False, "airline": False, "verified": True}).outcome == "full"


@pytest.mark.parametrize("state, word", [
    ({"days": 5, "flex": False, "airline": False}, "verified"),
    ({"days": 5, "flex": False, "airline": False, "verified": 1}, "verified"),
    ({"days": -1, "flex": False, "airline": False, "verified": True}, "days"),
    ({"days": 366, "flex": False, "airline": False, "verified": True}, "days"),
    ({"days": True, "flex": False, "airline": False, "verified": True}, "days"),
    ({"days": 5.0, "flex": False, "airline": False, "verified": True}, "days"),
    ({"days": 5, "flex": "yes", "airline": False, "verified": True}, "flex"),
    ("5 days", "state"),
    (None, "state"),
])
def test_run_rejects_a_state_outside_the_domain_with_a_clear_error(state, word):
    with pytest.raises(ValueError, match=word):
        flow.run(HAND_FLOW, state)


def test_run_stops_on_a_cycle_instead_of_looping():
    cyc = hand(d2={"then": "v", "else": "v"})
    with pytest.raises(flow.FlowError, match="cycle|step"):
        flow.run(cyc, flow.State(5, False, False, True))


def test_run_names_a_missing_node_and_a_malformed_node():
    with pytest.raises(flow.FlowError, match="nowhere"):
        flow.run(hand(a={"then": "nowhere"}), flow.State(5, False, True, True))
    with pytest.raises(flow.FlowError, match="'d2'.*op"):
        flow.run(hand(d2={"op": "~"}), flow.State(5, False, False, True))


@pytest.mark.parametrize("op, days, want", [
    ("<", 4, True), ("<", 5, False), ("<=", 5, True), ("<=", 6, False), (">", 6, True), (">", 5, False),
    (">=", 5, True), (">=", 4, False), ("==", 5, True), ("==", 6, False), ("!=", 6, True), ("!=", 5, False),
])
def test_every_days_operator_compares_as_written(op, days, want):
    f = {"start": "b", "nodes": {"b": {"type": "branch", "on": "days", "op": op, "value": 5, "then": "t", "else": "e"},
                                  "t": {"type": "outcome", "value": "full"}, "e": {"type": "outcome", "value": "deny"}}}
    assert flow.run(f, flow.State(days, False, False, True)).outcome == ("full" if want else "deny")


# -- the validator: a correct flow, then each failure with a small hand-made flow

def test_validator_accepts_the_hand_flow_and_reports_the_counts():
    report = flow.validate(HAND_FLOW)
    assert report["ok"] is True and report["errors"] == [] and report["warnings"] == []
    assert report["states"] == 2928 and report["states_reaching_terminal"] == 2928
    assert report["unverified_reaching_outcome"] == 0


def test_validator_ignores_keys_that_are_not_listed_for_the_node_type():
    f = hand(esc={"note": "hand over", "value": 7}, o_full={"then": 3}, v={"on": "days"})
    assert flow.validate(f)["ok"] is True


@pytest.mark.parametrize("bad", [None, [], "flow", 3, {}, {"start": "v"}, {"nodes": {}}, {"start": "v", "nodes": []},
                                 {"start": "v", "nodes": {}}, {"start": 3, "nodes": {"v": {"type": "escalate"}}}])
def test_validator_rejects_a_flow_without_a_usable_start_and_nodes(bad):
    report = flow.validate(bad)
    assert report["ok"] is False and report["errors"]
    assert report["states_reaching_terminal"] is None


def test_validator_rejects_a_start_that_is_not_a_node():
    f = copy.deepcopy(HAND_FLOW)
    f["start"] = "nowhere"
    assert has_error(f, "start", "nowhere")


def test_validator_rejects_a_reference_to_a_node_that_does_not_exist():
    assert has_error(hand(a={"else": "gone"}), "gone", "'a'")
    assert has_error(hand(v={"no": "gone"}), "gone", "'v'")


def test_validator_rejects_a_cycle():
    assert has_error(hand(d2={"then": "v"}), "cycle")
    assert has_error(hand(f={"then": "f"}), "cycle")


def test_validator_rejects_an_unknown_or_missing_node_type():
    f = hand(esc={"type": "refund"})
    assert has_error(f, "'esc'", "type")
    g = copy.deepcopy(HAND_FLOW)
    del g["nodes"]["esc"]["type"]
    assert has_error(g, "'esc'", "type")


@pytest.mark.parametrize("node_id, change, words", [
    ("v", {"yes": 5}, ("'v'", "yes")),
    ("a", {"on": "color"}, ("'a'", "on")),
    ("a", {"op": "<"}, ("'a'", "op")),
    ("a", {"value": "true"}, ("'a'", "value")),
    ("a", {"value": 1}, ("'a'", "value")),
    ("f", {"op": ">="}, ("'f'", "op")),
    ("d2", {"op": "~"}, ("'d2'", "op")),
    ("d2", {"value": "2"}, ("'d2'", "value")),
    ("d2", {"value": 2.5}, ("'d2'", "value")),
    ("d2", {"value": True}, ("'d2'", "value")),
    ("d2", {"then": None}, ("'d2'", "then")),
    ("o_full", {"value": "refund"}, ("'o_full'", "value")),
    ("o_full", {"value": "escalate"}, ("'o_full'", "value")),
    ("o_full", {"value": 1}, ("'o_full'", "value")),
])
def test_validator_rejects_an_ill_typed_node_and_names_the_node_and_key(node_id, change, words):
    assert has_error(hand(**{node_id: change}), *words)


def test_validator_rejects_a_missing_listed_key():
    g = copy.deepcopy(HAND_FLOW)
    del g["nodes"]["d14"]["else"]
    assert has_error(g, "'d14'", "else")
    h = copy.deepcopy(HAND_FLOW)
    del h["nodes"]["o_deny"]["value"]
    assert has_error(h, "'o_deny'", "value")


def test_validator_rejects_a_node_that_is_not_an_object():
    g = copy.deepcopy(HAND_FLOW)
    g["nodes"]["esc"] = "escalate"
    assert has_error(g, "'esc'", "object")


def test_validator_rejects_an_unverified_customer_reaching_an_outcome():
    no_check = copy.deepcopy(HAND_FLOW)
    no_check["start"] = "a"
    assert has_error(no_check, "verified", "outcome")
    inverted = hand(v={"yes": "esc", "no": "a"})
    report = flow.validate(inverted)
    assert report["ok"] is False and report["unverified_reaching_outcome"] > 0
    assert has_error(inverted, "verified", "outcome")


def test_validator_counts_unverified_states_that_reach_an_outcome():
    no_check = copy.deepcopy(HAND_FLOW)
    no_check["start"] = "a"
    assert flow.validate(no_check)["unverified_reaching_outcome"] == 366 * 2 * 2


def test_validator_allows_checking_verification_after_another_branch():
    late = {"start": "d", "nodes": {
        "d": {"type": "branch", "on": "days", "op": "<", "value": 2, "then": "v", "else": "v"},
        "v": {"type": "check_verified", "yes": "o", "no": "esc"},
        "o": {"type": "outcome", "value": "full"}, "esc": {"type": "escalate"}}}
    assert flow.validate(late)["ok"] is True


def test_validator_reports_every_structural_problem_at_once_and_skips_the_state_check():
    f = hand(a={"else": "gone"}, d2={"op": "~"}, esc={"type": "refund"})
    report = flow.validate(f)
    assert len(report["errors"]) >= 3
    assert report["states_reaching_terminal"] is None and report["unverified_reaching_outcome"] is None


def test_validator_reports_an_unreachable_node_as_a_warning_not_an_error():
    f = hand()
    f["nodes"]["spare"] = {"type": "outcome", "value": "deny"}
    report = flow.validate(f)
    assert report["ok"] is True and any("spare" in w for w in report["warnings"])


def test_the_state_check_finds_states_that_never_reach_a_terminal_node():
    """The static checks make this impossible for a flow that passes them; the check is run on a cycle to show it works."""
    cyc = hand(d2={"then": "v", "else": "v"})
    errors, reaching, unverified_outcomes = flow._state_check(cyc)
    assert reaching < 2928 and any("terminal" in e for e in errors)


# -- the exhaustive comparison and the mutation

def test_hand_flow_agrees_with_the_policy_function_on_all_2928_states():
    result = flow.compare(HAND_FLOW)
    assert result["states"] == 2928 and result["disagreements"] == 0 and result["first"] == []


def test_mutating_one_threshold_is_caught_by_the_exhaustive_comparison():
    mutated = copy.deepcopy(HAND_FLOW)
    mutated["nodes"]["d14"]["value"] = 13  # the one-line mutation
    result = flow.compare(mutated)
    assert result["disagreements"] == 1
    only = result["first"][0]
    assert only["state"] == {"days": 13, "flex": False, "airline": False, "verified": True}
    assert only["expected"] == "partial" and only["got"] == "full"
    assert only["trace"] == ["v", "a", "d2", "f", "d14", "o_full"]


def test_mutate_threshold_changes_one_value_on_a_copy():
    mutated = flow.mutate_threshold(HAND_FLOW, "d2", +1)
    assert mutated["nodes"]["d2"]["value"] == 3 and HAND_FLOW["nodes"]["d2"]["value"] == 2
    assert flow.compare(mutated)["disagreements"] == 2  # days 2, flex or standard, verified customer who canceled
    assert flow.mutate_threshold(HAND_FLOW, "d14", -1)["nodes"]["d14"]["value"] == 13


@pytest.mark.parametrize("node_id", ["f", "v", "o_full", "nowhere"])
def test_mutate_threshold_refuses_a_node_that_has_no_days_threshold(node_id):
    with pytest.raises(flow.FlowError, match=node_id):
        flow.mutate_threshold(HAND_FLOW, node_id)


def test_compare_lists_at_most_ten_disagreements_with_traces_but_counts_all():
    always_deny = {"start": "o", "nodes": {"o": {"type": "outcome", "value": "deny"}}}
    result = flow.compare(always_deny)
    expected_wrong = sum(flow.reference(s) != "deny" for s in flow.DOMAIN)
    assert result["disagreements"] == expected_wrong > 10
    assert len(result["first"]) == 10 and result["first"][0]["trace"] == ["o"]


def test_compare_counts_a_flow_that_cannot_run_as_disagreeing_on_every_state_with_a_clear_message():
    result = flow.compare({"start": "gone", "nodes": {}})
    assert result["disagreements"] == 2928
    assert "gone" in result["first"][0]["error"] and result["first"][0]["got"] is None


def test_compare_on_a_given_list_of_states_and_on_an_empty_list():
    few = [flow.State(13, False, False, True), flow.State(14, False, False, True)]
    assert flow.compare(HAND_FLOW, few)["states"] == 2
    assert flow.compare(HAND_FLOW, [])["states"] == 0 and flow.compare(HAND_FLOW, [])["disagreements"] == 0


# -- cost and independence of torch

def test_the_whole_domain_runs_and_validates_in_well_under_a_second():
    t0 = time.perf_counter()
    flow.validate(HAND_FLOW)
    flow.compare(HAND_FLOW)
    assert time.perf_counter() - t0 < 2


def test_flow_py_loads_with_torch_made_unimportable():
    snippet = ("import sys, runpy; sys.modules['torch'] = None; sys.path.insert(0, sys.argv[1]); "
               "ns = runpy.run_path(sys.argv[2]); print(len(ns['DOMAIN']))")
    r = subprocess.run([sys.executable, "-I", "-c", snippet, str(ROOT), str(WA / "flow.py")],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and r.stdout.strip() == "2928", r.stderr
