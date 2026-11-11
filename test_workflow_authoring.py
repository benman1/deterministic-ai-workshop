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


# ---------------------------------------------------------------- author.py (task 1.3): no model is called here

author = load("wa_author", "author.py")


def reply_of(flow_obj, before="", after=""):
    return before + json.dumps(flow_obj, indent=1) + after


def fake_result(reply, **changes):
    """What call_claude returns for a good call, with fields replaced."""
    base = {"exit_code": 0, "error": None, "reply": reply, "model": "claude-sonnet-5-5",
            "model_ids": ["claude-sonnet-5-5"], "usage": {"input_tokens": 3, "output_tokens": 5},
            "model_usage": {"claude-sonnet-5-5": {"inputTokens": 3}}, "total_cost_usd": 0.01, "duration_ms": 10,
            "duration_api_ms": 9, "num_turns": 1, "permission_denials": [], "stop_reason": "end_turn",
            "is_error": False, "terminal_reason": "completed", "seconds": 0.1}
    base.update(changes)
    return base


class FakeModel:
    """Answers each call from a script of replies (a string, or a dict that is used as the whole result)."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        item = self.replies.pop(0)
        return item if isinstance(item, dict) else fake_result(item)


POLICY_TEXT = (WA / "policy_small.md").read_text()
# The 14-day line moved to 38: standard fare, customer canceled, days 14 to 37 get partial where the policy says full.
# Measured on the development set: 6 of the 500 states differ (22 for a line at 114; 24 of 2,928 in all for 38).
# A line moved by one (13 or 15) differs on 0 or 1 development states, which is why the development set cannot settle
# the boundaries and the exhaustive comparison of task 1.4 does.
BAD_FLOW = hand(d14={"value": 38})
WORSE_FLOW = hand(d14={"value": 114})
DEV = author.dev_states()


def run_author(tmp_path, model, **kw):
    return author.author("small", POLICY_TEXT, tmp_path / "flow_final.json", tmp_path / "log.jsonl", call_model=model,
                         dev=kw.pop("dev", DEV), **kw)


def logged(tmp_path):
    return [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]


# -- the development set and the reply parser

def test_development_set_is_500_states_drawn_with_seed_11():
    assert DEV == random.Random(11).sample(flow.DOMAIN, 500)
    assert len(DEV) == len(set(DEV)) == 500
    assert sum(not s.verified for s in DEV) == 242


def test_extract_flow_reads_bare_json():
    got, why = author.extract_flow(json.dumps(HAND_FLOW))
    assert got == HAND_FLOW and why is None


def test_extract_flow_ignores_text_and_a_code_fence_around_the_json():
    text = "Here is the flow:\n\n```json\n" + json.dumps(HAND_FLOW, indent=2) + "\n```\n\nIt checks {verified} first."
    got, why = author.extract_flow(text)
    assert got == HAND_FLOW and why is None


def test_extract_flow_takes_the_last_flow_shaped_object_and_skips_nested_ones():
    other = {"start": "x", "nodes": {"x": {"type": "escalate"}}}
    got, _ = author.extract_flow(reply_of(other, "first try: ") + "\nbetter: " + reply_of(HAND_FLOW))
    assert got == HAND_FLOW
    got, _ = author.extract_flow(reply_of(HAND_FLOW) + ' and a note {"detail": 1}')
    assert got == HAND_FLOW  # a later object without start and nodes does not replace the flow


def test_extract_flow_returns_a_json_object_that_is_not_a_flow_for_the_validator_to_name():
    got, why = author.extract_flow('{"answer": "full"}')
    assert got == {"answer": "full"} and why is None
    assert has_error(got, "'start'")


@pytest.mark.parametrize("reply", ["", "   \n", None, 42, "I cannot do that.", "[1, 2, 3]", '{"start": "a", ',
                                   "{'start': 'a'}"])
def test_extract_flow_reports_a_reply_with_no_json_object(reply):
    got, why = author.extract_flow(reply)
    assert got is None and isinstance(why, str) and why


def test_extract_flow_says_what_is_wrong_when_the_braces_do_not_parse():
    _, why = author.extract_flow('{"start": "a",}')
    assert "valid JSON" in why


# -- the prompts

def test_draft_prompt_holds_the_policy_and_the_schema_and_nothing_about_evaluation():
    prompt = author.draft_prompt(POLICY_TEXT)
    assert POLICY_TEXT.strip() in prompt  # policy_small.md goes in as it is
    for word in ("check_verified", "branch", "outcome", "escalate", '"then"', '"else"', "0 to 365"):
        assert word in prompt, word
    # what author.py adds around the policy says nothing about the evaluation, the domain size, the seed or the repo
    scaffold = author.draft_prompt("POLICY").lower()
    for word in ("2928", "2,928", "seed", "development", "evaluation", "refund_outcome", "gate.py", "notebook",
                 "repository", "test", "exhaustive"):
        assert word not in scaffold, word
    assert "—" not in prompt


def failing_check(flow_obj):
    return author.check_flow(flow_obj, author.flowlib.DOMAIN)  # every state, so there are many failures to cut down


def test_revision_prompt_lists_exactly_ten_failing_states_with_the_policy_outcome_and_the_validator_message():
    bad = hand(f={"then": "o_deny"}, esc={"type": "outcome", "value": "deny"})  # wrong on many states, leaks unverified
    check = failing_check(bad)
    assert check["dev"]["disagreements"] > 10 and not check["passed"]
    prompt = author.revision_prompt(POLICY_TEXT, bad, check, None)
    lines = [l for l in prompt.splitlines() if l.startswith("- days=")]
    assert len(lines) == 10
    for item, line in zip(check["dev"]["first"], lines):
        s = item["state"]
        assert line == (f"- days={s['days']}, flex={str(s['flex']).lower()}, airline={str(s['airline']).lower()}, "
                        f"verified={str(s['verified']).lower()}: the policy gives {item['expected']}")
    assert "The flow checker reported" in prompt and "verified false reach an outcome" in prompt
    assert POLICY_TEXT.strip() in prompt and '"d14"' in prompt  # the policy again, and the flow being revised


def test_revision_prompt_shows_fewer_than_ten_when_fewer_fail_and_no_validator_section_when_it_passed():
    check = author.check_flow(BAD_FLOW, DEV)
    assert check["dev"]["disagreements"] == 6 and check["validator"]["ok"]
    prompt = author.revision_prompt(POLICY_TEXT, BAD_FLOW, check, None)
    lines = [l for l in prompt.splitlines() if l.startswith("- days=")]
    assert len(lines) == 6
    assert "The flow checker reported" not in prompt
    assert all("flex=false, airline=false, verified=true: the policy gives full" in l for l in lines)
    assert all(14 <= int(l.split("=")[1].split(",")[0]) <= 37 for l in lines)


def test_revision_prompt_after_a_reply_with_no_json_says_so_and_shows_no_flow_or_cases():
    prompt = author.revision_prompt(POLICY_TEXT, None, None, "the reply has no JSON object; reply with the flow")
    assert "could not be used: the reply has no JSON object" in prompt
    assert "- days=" not in prompt and "```json" not in prompt
    assert POLICY_TEXT.strip() in prompt


# -- the loop, with a fake model

def test_first_attempt_passes_one_call_one_log_line_and_the_flow_is_frozen(tmp_path):
    model = FakeModel(reply_of(HAND_FLOW))
    result = run_author(tmp_path, model)
    assert (result["status"], result["attempts"], result["calls_total"], result["frozen"]) == ("passed", 1, 1, True)
    assert json.loads((tmp_path / "flow_final.json").read_text()) == HAND_FLOW
    (entry,) = logged(tmp_path)
    assert entry["model"] == "claude-sonnet-5-5" and entry["kind"] == "draft" and entry["attempt"] == 1
    assert entry["prompt"] == model.prompts[0] == author.draft_prompt(POLICY_TEXT)
    assert entry["reply"] == reply_of(HAND_FLOW) and entry["usage"] == {"input_tokens": 3, "output_tokens": 5}
    assert entry["validator"]["ok"] is True and entry["dev_disagreements"] == 0 and entry["passed"] is True


def test_a_failing_draft_goes_back_as_a_revision_with_the_failing_cases(tmp_path):
    model = FakeModel(reply_of(BAD_FLOW), reply_of(HAND_FLOW))
    result = run_author(tmp_path, model)
    assert (result["status"], result["attempts"], result["calls_total"]) == ("passed", 2, 2)
    assert "flex=false, airline=false, verified=true: the policy gives full" in model.prompts[1]
    assert model.prompts[1] == author.revision_prompt(POLICY_TEXT, BAD_FLOW, author.check_flow(BAD_FLOW, DEV), None)
    first, second = logged(tmp_path)
    assert (first["kind"], second["kind"], second["attempt"]) == ("draft", "revision", 2)
    assert first["passed"] is False and first["dev_disagreements"] > 0
    assert json.loads((tmp_path / "flow_final.json").read_text()) == HAND_FLOW


def test_text_around_the_json_is_parsed(tmp_path):
    model = FakeModel(reply_of(HAND_FLOW, "Sure! Here is the flow.\n```json\n", "\n```\nLet me know."))
    assert run_author(tmp_path, model)["status"] == "passed"


def test_a_reply_with_no_json_is_a_failed_attempt_and_the_next_prompt_says_why(tmp_path):
    model = FakeModel("I would rather not.", reply_of(HAND_FLOW))
    result = run_author(tmp_path, model)
    assert (result["status"], result["attempts"]) == ("passed", 2)
    assert "could not be used" in model.prompts[1] and "no JSON object" in model.prompts[1]
    first = logged(tmp_path)[0]
    assert first["parse_error"] and first["validator"] is None and first["passed"] is False


def test_a_validator_failure_fails_the_check_even_when_the_verified_development_cases_agree():
    # no check_verified node: an unverified customer reaches an outcome
    leaky = hand()
    leaky["start"] = "a"
    check = author.check_flow(leaky, [s for s in DEV if s.verified])
    assert check["dev"]["disagreements"] == 0 and not check["validator"]["ok"] and not check["passed"]


def test_three_failed_attempts_freeze_the_last_flow_as_it_is_and_report_failure_without_a_fourth_call(tmp_path):
    worse = WORSE_FLOW
    model = FakeModel(reply_of(BAD_FLOW), reply_of(BAD_FLOW), reply_of(worse), reply_of(HAND_FLOW))
    result = run_author(tmp_path, model)
    assert (result["status"], result["attempts"], result["calls_total"], result["frozen"]) == ("failed", 3, 3, True)
    assert len(model.prompts) == 3 and len(model.replies) == 1
    assert json.loads((tmp_path / "flow_final.json").read_text()) == worse
    assert result["check"]["dev"]["disagreements"] > 0


def test_three_replies_with_no_json_freeze_nothing(tmp_path):
    result = run_author(tmp_path, FakeModel("no", "still no", "never"))
    assert (result["status"], result["frozen"], result["calls_total"]) == ("failed", False, 3)
    assert not (tmp_path / "flow_final.json").exists()


def test_the_ninth_call_is_refused_and_nothing_is_written(tmp_path):
    (tmp_path / "log.jsonl").write_text("".join(json.dumps({"policy": "big", "exit_code": 0, "reply": "x"}) + "\n"
                                                for _ in range(8)))
    model = FakeModel(reply_of(HAND_FLOW))
    with pytest.raises(author.BudgetExhausted, match="8 calls"):
        run_author(tmp_path, model)
    assert model.prompts == [] and not (tmp_path / "flow_final.json").exists()
    assert len(logged(tmp_path)) == 8


def test_the_budget_stops_a_run_part_way_when_seven_calls_are_already_used(tmp_path):
    (tmp_path / "log.jsonl").write_text("".join(json.dumps({"policy": "big", "exit_code": 0, "reply": "x"}) + "\n"
                                                for _ in range(7)))
    model = FakeModel(reply_of(BAD_FLOW), reply_of(BAD_FLOW))
    with pytest.raises(author.BudgetExhausted):
        run_author(tmp_path, model)
    assert len(model.prompts) == 1 and len(logged(tmp_path)) == 8 and not (tmp_path / "flow_final.json").exists()


def test_a_failed_call_stops_with_the_exit_code_writes_no_flow_and_is_logged(tmp_path):
    model = FakeModel(fake_result(None, exit_code=2, error="boom", model=None, model_ids=[], num_turns=None))
    with pytest.raises(author.CallFailed, match="boom") as info:
        run_author(tmp_path, model)
    assert info.value.code == 2
    assert not (tmp_path / "flow_final.json").exists()
    (entry,) = logged(tmp_path)
    assert entry["exit_code"] == 2 and entry["reply"] is None


def test_a_call_with_is_error_set_counts_as_failed(tmp_path):
    reply = fake_result("API error", exit_code=1, error="API error", is_error=True)
    with pytest.raises(author.CallFailed) as info:
        run_author(tmp_path, FakeModel(reply))
    assert info.value.code == 1 and not (tmp_path / "flow_final.json").exists()


@pytest.mark.parametrize("changes, words", [
    ({"num_turns": 3}, "num_turns"),
    ({"permission_denials": [{"tool_name": "Bash"}]}, "tool"),
    ({"model": "claude-haiku-5-5", "model_ids": ["claude-haiku-5-5"]}, "other than claude-sonnet-5-5"),
    ({"model": "claude-sonnet-5-5", "model_ids": ["claude-sonnet-5-5", "claude-haiku-5-5"]}, "claude-haiku-5-5"),
    ({"model": None, "model_ids": []}, "no model id"),
])
def test_an_invalid_run_stops_without_freezing_even_if_the_flow_is_right(tmp_path, changes, words):
    with pytest.raises(author.InvalidRun, match=words):
        run_author(tmp_path, FakeModel(fake_result(reply_of(HAND_FLOW), **changes)))
    assert not (tmp_path / "flow_final.json").exists()
    assert logged(tmp_path)[0]["run_problem"]


def test_a_rerun_after_an_invalid_run_is_refused(tmp_path):
    with pytest.raises(author.InvalidRun):
        run_author(tmp_path, FakeModel(fake_result(reply_of(HAND_FLOW), num_turns=2)))
    model = FakeModel(reply_of(HAND_FLOW))
    with pytest.raises(author.InvalidRun, match="invalid run"):
        run_author(tmp_path, model)
    assert model.prompts == []


def test_an_existing_flow_file_is_never_overwritten_and_no_call_is_made(tmp_path):
    (tmp_path / "flow_final.json").write_text("{}")
    model = FakeModel(reply_of(HAND_FLOW))
    with pytest.raises(author.AlreadyFrozen):
        run_author(tmp_path, model)
    assert model.prompts == [] and (tmp_path / "flow_final.json").read_text() == "{}"


def test_freeze_writes_the_parsed_flow_once_and_refuses_to_overwrite_it(tmp_path):
    out = tmp_path / "flow_final.json"
    author.freeze(HAND_FLOW, out)
    assert json.loads(out.read_text()) == HAND_FLOW
    with pytest.raises(author.AlreadyFrozen, match="does not change"):
        author.freeze(BAD_FLOW, out)
    assert json.loads(out.read_text()) == HAND_FLOW


def test_a_rerun_replays_the_log_and_carries_on_with_a_revision_not_a_new_draft(tmp_path):
    first = FakeModel(reply_of(BAD_FLOW), fake_result(None, exit_code=7, error="net down", model=None, model_ids=[]))
    with pytest.raises(author.CallFailed):
        run_author(tmp_path, first)  # attempt 1 logged, the revision call failed
    assert len(logged(tmp_path)) == 2
    second = FakeModel(reply_of(HAND_FLOW))
    result = run_author(tmp_path, second)
    assert (result["status"], result["attempts"], result["calls_total"]) == ("passed", 2, 3)
    assert second.prompts[0] == author.revision_prompt(POLICY_TEXT, BAD_FLOW, author.check_flow(BAD_FLOW, DEV), None)
    assert logged(tmp_path)[-1]["attempt"] == 2


def test_the_other_policies_log_lines_count_against_the_total_but_not_the_attempts(tmp_path):
    (tmp_path / "log.jsonl").write_text("".join(json.dumps({"policy": "big", "exit_code": 0, "reply": "x"}) + "\n"
                                                for _ in range(3)))
    result = run_author(tmp_path, FakeModel(reply_of(HAND_FLOW)))
    assert (result["attempts"], result["calls_total"]) == (1, 4)


# -- the call itself, with a fake runner

class Proc:
    def __init__(self, stdout="", stderr="", returncode=0):
        self.stdout, self.stderr, self.returncode = stdout, stderr, returncode


def test_call_claude_runs_the_protocol_command_in_an_empty_directory_outside_the_repo():
    seen = {}

    def runner(args, **kw):
        seen["args"], seen["kw"] = args, kw
        seen["empty"] = list(Path(kw["cwd"]).iterdir()) == []
        return Proc(json.dumps({"result": "hi", "num_turns": 1, "modelUsage": {"claude-sonnet-5-5": {"inputTokens": 1}},
                                "usage": {"output_tokens": 1}, "total_cost_usd": 0.5, "permission_denials": [],
                                "is_error": False, "credential_expires_at": "do-not-keep"}))
    got = author.call_claude("the prompt", runner=runner)
    args = seen["args"]
    assert args[:2] == ["claude", "-p"] and args[args.index("--model") + 1] == "claude-sonnet-5-5"
    assert args[args.index("--output-format") + 1] == "json"
    assert args[args.index("--tools") + 1] == ""  # an empty argument: no tools
    assert "--no-session-persistence" in args and "--safe-mode" in args
    assert seen["kw"]["input"] == "the prompt" and seen["empty"] is True
    assert not Path(seen["kw"]["cwd"]).exists()  # the scratch directory is removed afterwards
    assert not str(seen["kw"]["cwd"]).startswith(str(ROOT))
    assert (got["exit_code"], got["reply"], got["model"], got["num_turns"]) == (0, "hi", "claude-sonnet-5-5", 1)
    assert "credential_expires_at" not in json.dumps(got)  # a fixed list of fields is kept, not the whole output
    assert author.run_problem(got) is None


def test_call_claude_reports_a_missing_command_a_timeout_a_nonzero_exit_and_bad_output():
    def missing(args, **kw):
        raise FileNotFoundError("claude")

    def slow(args, **kw):
        raise subprocess.TimeoutExpired(args, 1)
    assert author.call_claude("p", runner=missing)["exit_code"] == 127
    assert "not found" in author.call_claude("p", runner=missing)["error"]
    assert author.call_claude("p", runner=slow)["exit_code"] == 124
    got = author.call_claude("p", runner=lambda a, **k: Proc("", "Error: no auth", 3))
    assert got["exit_code"] == 3 and "no auth" in got["error"] and got["reply"] is None
    for stdout in ("not json", "[1]", ""):
        got = author.call_claude("p", runner=lambda a, **k: Proc(stdout))
        assert got["exit_code"] == 65 and got["reply"] is None, stdout
    got = author.call_claude("p", runner=lambda a, **k: Proc(json.dumps({"result": "x", "is_error": True})))
    assert got["exit_code"] == 1 and got["error"] == "x"


# -- the command line

def run_main(tmp_path, path_dir, *extra):
    env = {"PATH": str(path_dir)}
    return subprocess.run([sys.executable, "-I", str(WA / "author.py"), "--policy", "small",
                           "--out", str(tmp_path / "flow_final.json"), "--log", str(tmp_path / "log.jsonl"), *extra],
                          capture_output=True, text=True, timeout=60, env=env)


def test_main_with_no_claude_command_exits_127_and_writes_no_flow(tmp_path):
    empty = tmp_path / "bin"
    empty.mkdir()
    r = run_main(tmp_path, empty)
    assert r.returncode == 127, (r.stdout, r.stderr)
    assert "not found" in r.stderr
    assert not (tmp_path / "flow_final.json").exists()
    (entry,) = [json.loads(l) for l in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert entry["exit_code"] == 127


def test_main_passes_the_claude_exit_code_through(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "claude"
    fake.write_text("#!/bin/sh\n/bin/cat > /dev/null\necho 'login required' >&2\nexit 9\n")
    fake.chmod(0o755)
    r = run_main(tmp_path, bin_dir)
    assert r.returncode == 9 and "login required" in r.stderr
    assert not (tmp_path / "flow_final.json").exists()


def test_main_end_to_end_with_a_stand_in_claude_command_that_returns_the_hand_flow(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    payload = json.dumps({"type": "result", "is_error": False, "num_turns": 1, "result": json.dumps(HAND_FLOW),
                          "modelUsage": {"claude-sonnet-5-5": {"inputTokens": 1}}, "permission_denials": [],
                          "usage": {"input_tokens": 1, "output_tokens": 1}})
    (tmp_path / "payload.json").write_text(payload)
    fake = bin_dir / "claude"
    fake.write_text(f"#!/bin/sh\n/bin/cat > /dev/null\n/bin/cat '{tmp_path / 'payload.json'}'\n")
    fake.chmod(0o755)
    r = run_main(tmp_path, bin_dir)
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert json.loads((tmp_path / "flow_final.json").read_text()) == HAND_FLOW
    assert "passed after 1 attempt" in r.stdout
    again = run_main(tmp_path, bin_dir)
    assert again.returncode == 13 and "already exists" in again.stderr


def test_author_py_loads_with_torch_and_anthropic_made_unimportable():
    snippet = ("import sys, runpy; sys.modules['torch'] = None; sys.modules['anthropic'] = None; "
               "ns = runpy.run_path(sys.argv[1]); print(ns['MAX_CALLS'], ns['MAX_ATTEMPTS'], ns['MODEL'])")
    r = subprocess.run([sys.executable, "-I", "-c", snippet, str(WA / "author.py")],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and r.stdout.split() == ["8", "3", "claude-sonnet-5-5"], r.stderr


# ---------------------------------------------------------------- evaluate_flow.py (task 1.4): the exhaustive check, no model

import hashlib

evaluate_flow = load("wa_evaluate_flow", "evaluate_flow.py")
FROZEN = WA / "flow_final.json"
CASES16 = [(d, f, a) for d in (1, 2, 13, 14) for f in (False, True) for a in (False, True)]


@pytest.fixture(scope="module")
def hand_eval():
    return evaluate_flow.evaluate(HAND_FLOW)


def test_a_correct_flow_has_no_disagreements_and_the_validator_accepts_it(hand_eval):
    r = hand_eval
    assert r["states"] == 2928 and r["disagreements"] == 0 and r["passed"] is True
    assert r["first_disagreements"] == []
    assert r["validator"]["ok"] is True and r["validator"]["errors"] == []
    assert r["validator"]["states_reaching_terminal"] == 2928 and r["validator"]["unverified_reaching_outcome"] == 0


def test_the_sixteen_boundary_combinations_are_reported_separately_each_with_its_trace(hand_eval):
    b = hand_eval["boundary"]
    assert b["combinations"] == 16 and b["disagreements"] == 0 and len(b["cases"]) == 16
    assert [(c["days"], c["flex"], c["airline"]) for c in b["cases"]] == CASES16
    assert all(c["verified"] is True and c["agrees"] is True and c["expected"] == c["got"] for c in b["cases"])
    by_case = {(c["days"], c["flex"], c["airline"]): c for c in b["cases"]}
    assert by_case[(13, False, False)]["expected"] == "partial"
    assert by_case[(13, False, False)]["trace"] == ["v", "a", "d2", "f", "d14", "o_partial"]
    assert by_case[(1, True, False)]["expected"] == "deny" and by_case[(14, False, False)]["expected"] == "full"
    assert by_case[(2, False, True)]["expected"] == "full"


def test_a_flow_one_day_off_at_a_boundary_is_counted_on_the_total_and_on_the_boundary_list():
    off = hand(d14={"value": 13})
    r = evaluate_flow.evaluate(off)
    assert r["disagreements"] == 1 and r["passed"] is False
    (only,) = r["first_disagreements"]
    assert only["state"] == {"days": 13, "flex": False, "airline": False, "verified": True}
    assert only["expected"] == "partial" and only["got"] == "full"
    assert only["trace"] == ["v", "a", "d2", "f", "d14", "o_full"]
    assert r["boundary"]["disagreements"] == 1
    bad = [c for c in r["boundary"]["cases"] if not c["agrees"]]
    assert [(c["days"], c["flex"], c["airline"], c["got"]) for c in bad] == [(13, False, False, "full")]


def test_a_flow_wrong_away_from_the_boundary_counts_in_the_total_not_in_the_boundary_list():
    # an airline cancellation 100 days out is denied: wrong on 2 states (flex or not, verified), none a boundary case
    wrong = hand(a={"then": "x100"})
    wrong["nodes"]["x100"] = {"type": "branch", "on": "days", "op": "==", "value": 100, "then": "o_deny", "else": "o_full"}
    r = evaluate_flow.evaluate(wrong)
    assert r["disagreements"] == 2 and r["boundary"]["disagreements"] == 0
    assert {(x["state"]["days"], x["got"]) for x in r["first_disagreements"]} == {(100, "deny")}


def test_at_most_ten_disagreements_are_listed_with_traces_but_all_are_counted():
    r = evaluate_flow.evaluate({"start": "o", "nodes": {"o": {"type": "outcome", "value": "deny"}}})
    assert r["disagreements"] == sum(flow.reference(s) != "deny" for s in flow.DOMAIN) > 10
    assert len(r["first_disagreements"]) == 10 and r["first_disagreements"][0]["trace"] == ["o"]
    assert r["first_disagreements"][0]["state"] == flow.DOMAIN[0]._asdict()  # domain order: days 0 first


def test_validator_findings_are_recorded_even_when_the_flow_leaks_unverified_customers():
    leaky = hand(v={"yes": "a", "no": "a"})  # never escalates
    r = evaluate_flow.evaluate(leaky)
    assert r["validator"]["ok"] is False and r["validator"]["unverified_reaching_outcome"] == 1464
    assert any("verified false" in e for e in r["validator"]["errors"])
    assert r["disagreements"] == 1464  # every unverified state: the reference escalates and the flow does not
    assert r["mutation_disagreements"] is None and r["mutation_caught"] is False  # no mutation on a flow that fails
    assert "validate" in r["mutation_note"]


def test_a_flow_that_cannot_run_is_counted_as_disagreeing_everywhere_and_is_not_mutated():
    r = evaluate_flow.evaluate({"start": "gone", "nodes": {"x": {"type": "escalate"}}})
    assert r["disagreements"] == 2928 and r["validator"]["ok"] is False
    assert "gone" in r["first_disagreements"][0]["error"]
    assert r["mutation_disagreements"] is None and r["mutations_tried"] == []


def test_the_mutation_check_changes_a_copy_by_one_and_the_comparison_counts_more_than_zero(hand_eval):
    assert hand_eval["mutation_caught"] is True and hand_eval["mutation_disagreements"] == 1
    m = hand_eval["mutation"]
    assert (m["node"], m["delta"], m["threshold_before"], m["threshold_after"]) == ("d14", -1, 14, 13)
    assert m["first"][0]["state"] == {"days": 13, "flex": False, "airline": False, "verified": True}
    assert [(t["node"], t["delta"], t["disagreements"], t["changed_states"]) for t in hand_eval["mutations_tried"]] == [
        ("d14", -1, 1, 1), ("d14", 1, 1, 1), ("d2", -1, 2, 2), ("d2", 1, 2, 2)]  # baseline 0: the two counts agree


def test_on_a_flow_that_already_differs_the_mutation_is_judged_by_the_states_it_changes():
    r = evaluate_flow.evaluate(hand(d14={"value": 13}))  # 1 disagreement already (day 13)
    assert r["disagreements"] == 1 and r["mutation_caught"] is True
    down, up = r["mutations_tried"][0], r["mutations_tried"][1]
    assert (down["threshold_after"], down["disagreements"], down["changed_states"]) == (12, 2, 1)
    assert (up["threshold_after"], up["disagreements"], up["changed_states"]) == (14, 0, 1)  # repairs it
    assert r["mutation_disagreements"] == 2 and r["mutation"]["changed_states"] == 1


def test_the_mutation_check_leaves_the_flow_it_was_given_untouched():
    f = copy.deepcopy(HAND_FLOW)
    evaluate_flow.evaluate(f)
    assert f == HAND_FLOW


def test_the_mutation_check_tries_the_highest_threshold_first_and_skips_branches_that_are_not_on_days():
    f = hand()
    f["nodes"]["d99"] = {"type": "branch", "on": "days", "op": ">=", "value": 99, "then": "o_full", "else": "d14"}
    f["nodes"]["f"]["else"] = "d99"
    r = evaluate_flow.evaluate(f)
    assert [t["node"] for t in r["mutations_tried"]] == ["d99", "d99", "d14", "d14", "d2", "d2"]
    assert all(t["node"] != "f" and t["node"] != "a" for t in r["mutations_tried"])


def test_a_mutation_that_changes_nothing_is_reported_as_not_caught():
    dead = {"start": "v", "nodes": {"v": {"type": "check_verified", "yes": "o", "no": "e"}, "e": {"type": "escalate"},
                                    "o": {"type": "outcome", "value": "full"},
                                    "dead": {"type": "branch", "on": "days", "op": ">=", "value": 5, "then": "o", "else": "o"}}}
    r = evaluate_flow.evaluate(dead)
    assert r["mutation_disagreements"] is None and r["mutation_caught"] is False and r["mutation"] is None
    assert [t["changed_states"] for t in r["mutations_tried"]] == [0, 0]
    assert r["disagreements"] > 0  # the copy's disagreements are only the flow's own, so they must not count as a catch
    assert "no mutation" in r["mutation_note"]


def test_a_flow_with_no_days_branch_has_nothing_to_mutate():
    r = evaluate_flow.evaluate({"start": "v", "nodes": {"v": {"type": "check_verified", "yes": "o", "no": "e"},
                                                          "o": {"type": "outcome", "value": "full"}, "e": {"type": "escalate"}}})
    assert r["mutations_tried"] == [] and r["mutation_caught"] is False and "no days branch" in r["mutation_note"]


def test_the_results_are_plain_json_and_do_not_depend_on_the_run(hand_eval):
    again = evaluate_flow.evaluate(HAND_FLOW)
    assert json.dumps(again, sort_keys=True) == json.dumps(hand_eval, sort_keys=True)  # no clock, no randomness


# -- the command line

def run_eval(tmp_path, flow_obj_or_text, *extra):
    src = tmp_path / "flow_in.json"
    src.write_text(flow_obj_or_text if isinstance(flow_obj_or_text, str) else json.dumps(flow_obj_or_text))
    out = tmp_path / "out" / "flow_results.json"
    out.parent.mkdir(exist_ok=True)
    r = subprocess.run([sys.executable, "-I", str(WA / "evaluate_flow.py"), "--flow", str(src), "--out", str(out), *extra],
                       capture_output=True, text=True, timeout=120)
    return r, src, out


def test_main_writes_flow_results_with_the_keys_the_plan_names_and_leaves_the_flow_file_alone(tmp_path):
    r, src, out = run_eval(tmp_path, HAND_FLOW)
    assert r.returncode == 0, (r.stdout, r.stderr)
    before = src.read_bytes()
    res = json.loads(out.read_text())
    assert res["states"] == 2928 and isinstance(res["disagreements"], int) and res["mutation_disagreements"] > 0
    assert res["flow_file"] == "flow_in.json" and res["flow_sha256"] == hashlib.sha256(before).hexdigest()
    assert src.read_bytes() == before
    assert "0 of 2928" in r.stdout and "mutation" in r.stdout


def test_main_exits_2_and_writes_nothing_for_a_missing_flow_file(tmp_path):
    out = tmp_path / "flow_results.json"
    r = subprocess.run([sys.executable, "-I", str(WA / "evaluate_flow.py"), "--flow", str(tmp_path / "nope.json"),
                        "--out", str(out)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and "nope.json" in r.stderr and not out.exists()


@pytest.mark.parametrize("text", ["not json", "[1, 2]", ""])
def test_main_exits_2_and_writes_nothing_for_a_file_that_is_not_a_json_object(tmp_path, text):
    r, src, out = run_eval(tmp_path, text)
    assert r.returncode == 2 and "flow_in.json" in r.stderr and not out.exists()


def test_main_exits_2_when_the_results_cannot_be_written(tmp_path):
    src = tmp_path / "flow_in.json"
    src.write_text(json.dumps(HAND_FLOW))
    r = subprocess.run([sys.executable, "-I", str(WA / "evaluate_flow.py"), "--flow", str(src),
                        "--out", str(tmp_path / "no_such_dir" / "r.json")], capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and "cannot write" in r.stderr


def test_main_exits_1_but_still_writes_the_results_when_the_mutation_check_does_not_count_anything(tmp_path):
    r, src, out = run_eval(tmp_path, {"start": "o", "nodes": {"o": {"type": "outcome", "value": "full"}}})
    assert r.returncode == 1 and "mutation" in r.stderr
    res = json.loads(out.read_text())
    assert res["mutation_caught"] is False and res["disagreements"] > 0


def test_main_reports_a_flow_with_disagreements_with_exit_0_because_the_count_is_the_result(tmp_path):
    r, src, out = run_eval(tmp_path, hand(d14={"value": 13}))
    assert r.returncode == 0 and "1 of 2928" in r.stdout
    assert json.loads(out.read_text())["disagreements"] == 1


def test_evaluate_flow_py_loads_with_torch_made_unimportable():
    snippet = ("import sys, runpy; sys.modules['torch'] = None; ns = runpy.run_path(sys.argv[1]); "
               "print(len(ns['BOUNDARY_DAYS']), ns['SHOWN'])")
    r = subprocess.run([sys.executable, "-I", "-c", snippet, str(WA / "evaluate_flow.py")],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and r.stdout.split() == ["4", "10"], r.stderr


# -- the frozen flow and its committed results (these two files are the record)

def test_the_committed_results_are_what_the_script_gives_for_the_frozen_flow_and_name_its_hash():
    res = json.loads((WA / "flow_results.json").read_text())
    fresh = evaluate_flow.evaluate(flow.load_flow(FROZEN))
    assert res["flow_sha256"] == hashlib.sha256(FROZEN.read_bytes()).hexdigest() and res["flow_file"] == "flow_final.json"
    assert {k: v for k, v in res.items() if k not in ("flow_file", "flow_sha256")} == fresh
    assert res["states"] == 2928 and isinstance(res["disagreements"], int) and res["mutation_disagreements"] > 0
