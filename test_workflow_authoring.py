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


# ---------------------------------------------------------------- runtime_baseline.py: the small-model baseline (task 2.1)
# Nothing here loads the Qwen model or the torch library: the model is a fake that records the prompts it is given.

import contextlib
import fcntl
import io
import shutil
import types

import numpy as np

rb = load("wa_runtime", "runtime_baseline.py")

TOTAL_PAIRS = 516 * 3
SNAPSHOT_NAME = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class FakeGenerate:
    """Stands in for the model: records every prompt; `reply` is a string or a function of the prompt."""

    def __init__(self, reply="full", fail_at=(), interrupt_at=None, on_call=None):
        self.reply, self.fail_at, self.interrupt_at, self.on_call = reply, set(fail_at), interrupt_at, on_call
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        n = len(self.prompts)
        if self.on_call:
            self.on_call(n)
        if n == self.interrupt_at:
            raise KeyboardInterrupt
        if n in self.fail_at:
            raise RuntimeError(f"boom {n}")
        return rb.Generation(self.reply(prompt) if callable(self.reply) else self.reply, 450, 2, False)


class Clock:
    """Each call moves 0.5 s on, so a generation timed by two calls takes 0.5 s."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 0.5
        return self.t


def run_rb(tmp_path, gen, *extra, swap=lambda: (1000.0, 4096.0), sleeps=None, info=None, preflight=None, loader=None):
    out, manifest = tmp_path / "runtime_outputs.jsonl", tmp_path / "runtime_manifest.json"
    log, loads = io.StringIO(), []

    def default_loader(snapshot):
        loads.append(snapshot)
        return rb.Model(gen, info or {"torch": "0.0-fake", "transformers": "0.0-fake", "load_seconds": 1.5})

    code = rb.main(["--out", str(out), "--manifest", str(manifest), *extra], loader=loader or default_loader,
                   preflight=preflight or (lambda cache_dir: tmp_path / "snapshot"), swap_reader=swap,
                   sleep=(sleeps.append if sleeps is not None else (lambda s: None)), clock=Clock(), log=log)
    return types.SimpleNamespace(code=code, out=out, manifest=manifest, log=log.getvalue(), loads=loads)


# -- the reply parser

@pytest.mark.parametrize("reply, want", [
    ("full", "full"), ("partial", "partial"), ("deny", "deny"),                    # a valid word
    ("Full", "full"), ("  DENY\n", "deny"),                                         # case and white space
    ("full.", "full"), ("**partial**", "partial"), ('"deny"', "deny"), ("deny!", "deny"),   # punctuation
    ("Answer: partial", "partial"), ("full refund", "full"), ("full full", "full"),
    ("<think>\n\n</think>\n\nfull", "full"),                                        # the empty think block of the chat template
])
def test_parse_outcome_reads_exactly_one_of_the_three_words(reply, want):
    assert rb.parse_outcome(reply) == want


@pytest.mark.parametrize("reply", [
    "", "   ", "maybe", "denied", "escalate", "fullest", "undeny", "no refund",     # none of the three words
    "full or partial", "partial, not full", "deny deny full",                       # more than one word: not an answer
    "<think>\nThe policy says deny",                                                # reasoning cut by the token limit is not an answer
])
def test_parse_outcome_gives_none_for_an_invalid_reply(reply):
    assert rb.parse_outcome(reply) is None


@pytest.mark.parametrize("bad", [None, 3, b"full", ["full"]])
def test_parse_outcome_refuses_a_reply_that_is_not_text(bad):
    with pytest.raises(TypeError, match="text"):
        rb.parse_outcome(bad)


# -- the cases

def test_516_cases_the_16_boundary_combinations_first_then_500_random_ones():
    cases = rb.build_cases()
    assert len(cases) == 516 and len({c.id for c in cases}) == 516
    assert [c.kind for c in cases] == ["boundary"] * 16 + ["random"] * 500
    assert [(c.days, c.flex, c.airline) for c in cases[:16]] == [
        (d, f, a) for d in (1, 2, 13, 14) for f in (False, True) for a in (False, True)]


def test_random_cases_are_seed_23_of_the_verified_non_boundary_states_in_domain_order():
    boundary = {(d, f, a) for d in (1, 2, 13, 14) for f in (False, True) for a in (False, True)}
    population = [(d, f, a) for d in range(366) for f in (False, True) for a in (False, True) if (d, f, a) not in boundary]
    assert len(population) == 1448
    want = random.Random(23).sample(population, 500)
    assert [(c.days, c.flex, c.airline) for c in rb.build_cases()[16:]] == want


def test_the_random_cases_reproduce_the_outcome_counts_the_protocol_measured():
    cases = rb.build_cases()
    count = lambda cs: {o: sum(1 for c in cs if rb.expected(c) == o) for o in ("full", "partial", "deny")}  # noqa: E731
    assert count(cases[16:]) == {"full": 493, "partial": 6, "deny": 1}
    assert count(cases[:16]) == {"full": 12, "partial": 2, "deny": 2}
    assert count(cases) == {"full": 505, "partial": 8, "deny": 3}   # always "full" scores 505 of 516


def test_expected_is_the_policy_function_for_a_verified_customer():
    for c in rb.build_cases():
        assert rb.expected(c) == gate.refund_outcome(c.days, c.flex, c.airline)


def test_case_ids_name_the_state_and_building_the_cases_twice_gives_the_same_list():
    first = rb.build_cases()
    assert first == rb.build_cases()
    assert first[0].id == "boundary-d1-std-customer" and first[7].id == "boundary-d2-flex-airline"
    assert all(c.id.startswith(c.kind + "-d") for c in first)


def test_a_case_id_can_be_rebuilt_from_its_state():
    for c in rb.build_cases()[:40]:
        assert rb.case_id(c.kind, c.days, c.flex, c.airline) == c.id


# -- the prompt

def test_the_prompt_holds_the_policy_the_case_in_the_wording_and_asks_for_one_word():
    policy = (WA / "policy_small.md").read_text()
    case = rb.build_cases()[3]   # days 1, flexible, airline canceled
    for name in wordings.WORDINGS:
        p = rb.build_prompt(policy, case, name)
        assert policy.strip() in p and wordings.render(name, case.days, case.flex, case.airline) in p
        assert "full, partial or deny" in p and "one word" in p


def test_the_three_prompts_of_one_case_differ_only_in_the_wording():
    policy = (WA / "policy_small.md").read_text()
    case = rb.build_cases()[20]
    prompts = {n: rb.build_prompt(policy, case, n) for n in wordings.WORDINGS}
    assert len(set(prompts.values())) == 3
    masked = {n: p.replace(wordings.render(n, case.days, case.flex, case.airline), "<CASE>") for n, p in prompts.items()}
    assert len(set(masked.values())) == 1 and "<CASE>" in next(iter(masked.values()))


def test_the_prompt_says_nothing_about_verification_beyond_the_policy_and_names_no_outcome_for_the_case():
    policy = (WA / "policy_small.md").read_text()
    p = rb.build_prompt(policy, rb.build_cases()[0], "short")
    assert p.replace(policy.strip(), "").lower().count("verif") == 0
    assert "expected" not in p.lower()


def test_an_unknown_wording_fails_with_a_clear_error():
    with pytest.raises(ValueError, match="wording"):
        rb.build_prompt("policy", rb.build_cases()[0], "verbose")


# -- the generator around the model (fake tokenizer and network: the settings are what the plan fixes)

class FakeTok:
    pad_token_id, eos_token_id = 7, 9
    VOCAB = {1: "full", 2: "partial", 3: "deny"}

    def __init__(self, n_prompt=5):
        self.n_prompt, self.template_calls = n_prompt, []

    def apply_chat_template(self, messages, **kw):
        self.template_calls.append((messages, kw))
        return "<chat>" + messages[0]["content"]

    def __call__(self, text, return_tensors=None):
        self.encoded, self.return_tensors = text, return_tensors
        return {"input_ids": np.zeros((1, self.n_prompt), dtype=int), "attention_mask": np.ones((1, self.n_prompt), dtype=int)}

    def decode(self, ids, skip_special_tokens=False):
        self.decoded = (list(ids), skip_special_tokens)
        return "".join(self.VOCAB.get(i, "?") for i in ids)


class FakeNet:
    def __init__(self, new, eos=(9, 8)):
        self.new, self.generation_config = new, types.SimpleNamespace(eos_token_id=list(eos))

    def generate(self, **kw):
        self.kw = kw
        return np.array([[0] * kw["input_ids"].shape[1] + list(self.new)])


FAKE_TORCH = types.SimpleNamespace(inference_mode=contextlib.nullcontext)


def test_the_generator_asks_for_greedy_decoding_without_thinking_and_at_most_8_new_tokens():
    tok, net = FakeTok(), FakeNet([1, 9])
    rb.make_generator(tok, net, FAKE_TORCH)("USER TEXT")
    messages, kw = tok.template_calls[0]
    assert messages == [{"role": "user", "content": "USER TEXT"}]
    assert kw == {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
    assert tok.encoded == "<chat>USER TEXT" and tok.return_tensors == "pt"
    g = net.kw
    assert (g["do_sample"], g["max_new_tokens"], g["pad_token_id"]) == (False, 8, 7)
    assert g["temperature"] is None and g["top_p"] is None and g["top_k"] is None
    assert rb.MAX_NEW_TOKENS == 8


def test_the_generator_reports_text_prompt_tokens_new_tokens_and_a_stop():
    tok = FakeTok(n_prompt=444)
    g = rb.make_generator(tok, FakeNet([2, 9]), FAKE_TORCH)("x")
    assert g == rb.Generation("partial", 444, 2, False)
    assert tok.decoded == ([2], True)   # the stop token is cut and special tokens are skipped


def test_the_generator_stops_on_any_of_the_stop_tokens_the_model_names():
    assert rb.make_generator(FakeTok(), FakeNet([3, 8]), FAKE_TORCH)("x").text == "deny"


def test_the_generator_flags_an_answer_cut_by_the_token_limit():
    g = rb.make_generator(FakeTok(), FakeNet([1, 4, 4, 4, 4, 4, 4, 4]), FAKE_TORCH)("x")
    assert g.new_tokens == 8 and g.hit_limit is True and g.text.startswith("full")


def test_a_stop_on_exactly_the_eighth_token_is_not_counted_as_hitting_the_limit():
    g = rb.make_generator(FakeTok(), FakeNet([1, 4, 4, 4, 4, 4, 4, 9]), FAKE_TORCH)("x")
    assert (g.new_tokens, g.hit_limit) == (8, False) and g.text.startswith("full")


def test_the_generator_handles_a_model_that_stops_at_once():
    g = rb.make_generator(FakeTok(), FakeNet([9]), FAKE_TORCH)("x")
    assert (g.text, g.new_tokens, g.hit_limit) == ("", 1, False)


# -- the offline cache

def make_cache(root, *, shards=("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"), commit=SNAPSHOT_NAME,
               main_ref=True, skip=()):
    repo = root / "models--Qwen--Qwen3-1.7B"
    snap = repo / "snapshots" / commit
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")
    (snap / "tokenizer.json").write_text("{}")
    (snap / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {f"w{i}": s for i, s in enumerate(shards)}}))
    for s in shards:
        if s not in skip:
            (snap / s).write_bytes(b"x")
    if main_ref:
        (repo / "refs").mkdir()
        (repo / "refs" / "main").write_text(commit)
    return snap


def test_find_snapshot_returns_the_snapshot_directory_of_a_complete_cache(tmp_path):
    snap = make_cache(tmp_path)
    assert rb.find_snapshot(cache_dir=tmp_path) == snap


def test_find_snapshot_prefers_the_commit_in_refs_main(tmp_path):
    make_cache(tmp_path, commit="aaa", main_ref=False)
    repo = tmp_path / "models--Qwen--Qwen3-1.7B"
    shutil.copytree(repo / "snapshots" / "aaa", repo / "snapshots" / "bbb")
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text("bbb\n")
    assert rb.find_snapshot(cache_dir=tmp_path) == repo / "snapshots" / "bbb"


def test_find_snapshot_falls_back_to_a_complete_snapshot_when_refs_main_names_an_incomplete_one(tmp_path):
    make_cache(tmp_path, commit="aaa", main_ref=False)
    repo = tmp_path / "models--Qwen--Qwen3-1.7B"
    (repo / "snapshots" / "bbb").mkdir()   # empty: a download that never finished
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text("bbb")
    assert rb.find_snapshot(cache_dir=tmp_path) == repo / "snapshots" / "aaa"


def test_find_snapshot_names_the_cache_path_and_the_model_when_the_model_is_missing(tmp_path):
    with pytest.raises(rb.UserError) as e:
        rb.find_snapshot(cache_dir=tmp_path)
    assert str(tmp_path) in str(e.value) and "Qwen/Qwen3-1.7B" in str(e.value)


def test_find_snapshot_refuses_a_cache_that_lacks_a_weight_shard(tmp_path):
    make_cache(tmp_path, skip=("model-00002-of-00002.safetensors",))
    with pytest.raises(rb.UserError, match="model-00002-of-00002.safetensors") as e:
        rb.find_snapshot(cache_dir=tmp_path)
    assert str(tmp_path) in str(e.value)


@pytest.mark.parametrize("missing", ["config.json", "tokenizer.json"])
def test_find_snapshot_refuses_a_cache_that_lacks_the_config_or_the_tokenizer(tmp_path, missing):
    snap = make_cache(tmp_path)
    (snap / missing).unlink()
    with pytest.raises(rb.UserError, match=missing) as e:
        rb.find_snapshot(cache_dir=tmp_path)
    assert str(tmp_path) in str(e.value)


def test_find_snapshot_refuses_a_cache_whose_shard_index_cannot_be_read(tmp_path):
    snap = make_cache(tmp_path)
    (snap / "model.safetensors.index.json").write_text("not json")
    with pytest.raises(rb.UserError, match="unreadable") as e:
        rb.find_snapshot(cache_dir=tmp_path)
    assert str(tmp_path) in str(e.value)


def test_find_snapshot_accepts_a_single_file_model_and_refuses_a_cache_with_no_weights(tmp_path):
    snap = make_cache(tmp_path, shards=("model.safetensors",))
    (snap / "model.safetensors.index.json").unlink()
    assert rb.find_snapshot(cache_dir=tmp_path) == snap
    (snap / "model.safetensors").unlink()
    with pytest.raises(rb.UserError, match="weights"):
        rb.find_snapshot(cache_dir=tmp_path)


def test_default_cache_dir_is_the_hugging_face_hub_cache():
    d = rb.default_cache_dir()
    assert isinstance(d, Path) and d.name == "hub"


def test_a_model_missing_from_the_cache_stops_the_run_naming_the_cache_path_and_writes_nothing(tmp_path, capsys):
    out, manifest = tmp_path / "o.jsonl", tmp_path / "m.json"
    loads = []
    code = rb.main(["--out", str(out), "--manifest", str(manifest), "--cache-dir", str(tmp_path / "empty_cache")],
                   loader=lambda s: loads.append(s), log=io.StringIO())
    err = capsys.readouterr().err
    assert code == 1 and str(tmp_path / "empty_cache") in err and err.startswith("error:")
    assert loads == [] and not out.exists() and not manifest.exists()


def test_the_script_run_for_real_exits_1_naming_the_cache_path_when_the_model_is_not_cached(tmp_path):
    r = subprocess.run([sys.executable, "-I", str(WA / "runtime_baseline.py"), "--limit", "1", "--cache-dir", str(tmp_path / "nocache"),
                        "--out", str(tmp_path / "o.jsonl"), "--manifest", str(tmp_path / "m.json")],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 1 and str(tmp_path / "nocache") in r.stderr and not (tmp_path / "o.jsonl").exists()


# -- machine care

def test_parse_swap_reads_used_and_total_in_megabytes():
    assert rb.parse_swap("total = 4096.00M  used = 2527.75M  free = 1568.25M  (encrypted)") == (2527.75, 4096.0)
    assert rb.parse_swap("total = 2.00G  used = 512.00M  free = 1536.00M") == (512.0, 2048.0)
    assert rb.parse_swap("") is None and rb.parse_swap("vm.swapusage: unavailable") is None


def test_no_wait_when_swap_is_at_or_below_95_percent():
    sleeps = []
    for used in (0.0, 3000.0, 3891.2):   # 3891.2 of 4096 is exactly 95%
        r = rb.wait_for_swap(lambda used=used: (used, 4096.0), sleeps.append)
        assert r["waited_seconds"] == 0 and r["gave_up"] is False
    assert sleeps == []


def test_swap_just_above_95_percent_makes_the_run_wait_one_minute():
    readings = iter([(3900.0, 4096.0), (3800.0, 4096.0)])   # 95.2%, then 92.8%
    sleeps = []
    r = rb.wait_for_swap(lambda: next(readings), sleeps.append)
    assert sleeps == [60] and r["waited_seconds"] == 60 and r["gave_up"] is False


def test_wait_checks_every_minute_until_swap_falls_to_95_percent():
    readings = iter([(4000.0, 4096.0), (3999.0, 4096.0), (3995.0, 4096.0), (3500.0, 4096.0)])
    sleeps = []
    r = rb.wait_for_swap(lambda: next(readings), sleeps.append)
    assert sleeps == [60, 60, 60] and r["waited_seconds"] == 180 and r["gave_up"] is False and r["checks"] == 4


def test_wait_gives_up_after_30_minutes_and_goes_on():
    sleeps = []
    r = rb.wait_for_swap(lambda: (4090.0, 4096.0), sleeps.append)
    assert sleeps == [60] * 30 and r["waited_seconds"] == 1800 and r["gave_up"] is True and r["checks"] == 31


def test_wait_goes_on_when_swap_cannot_be_read():
    sleeps = []
    r = rb.wait_for_swap(lambda: None, sleeps.append)
    assert sleeps == [] and r["gave_up"] is False and r["fraction"] is None


# -- the run: output lines, resume, limit

def test_a_full_run_writes_one_line_per_case_and_wording_in_case_major_order(tmp_path):
    r = run_rb(tmp_path, FakeGenerate("full"))
    assert r.code == 0
    rows = jsonl(r.out)
    assert len(rows) == TOTAL_PAIRS == len(r.loads) * TOTAL_PAIRS
    assert len({(x["case"], x["wording"]) for x in rows}) == TOTAL_PAIRS
    cases = rb.build_cases()
    assert [(x["case"], x["wording"]) for x in rows[:6]] == [
        (cases[0].id, "sentence"), (cases[0].id, "short"), (cases[0].id, "terse"),
        (cases[1].id, "sentence"), (cases[1].id, "short"), (cases[1].id, "terse")]
    assert [x["case"] for x in rows][::3] == [c.id for c in cases]


def test_each_record_holds_the_reply_the_parsed_outcome_the_expected_outcome_tokens_seconds_and_swap(tmp_path):
    gen = FakeGenerate(lambda prompt: "Partial." if "refund 2 days before departure" in prompt else "banana")  # the policy text itself says "2 days"
    r = run_rb(tmp_path, gen, "--limit", "8")
    rows = jsonl(r.out)
    first = rows[0]
    assert first == {"case": "boundary-d1-std-customer", "kind": "boundary", "days": 1, "flex": False, "airline": False,
                     "wording": "sentence", "expected": "deny", "reply": "banana", "outcome": None, "prompt_tokens": 450,
                     "new_tokens": 2, "hit_limit": False, "seconds": 0.5, "swap_used_mb": 1000.0}
    two = [x for x in rows if x["days"] == 2 and x["wording"] == "sentence"]
    assert two and all(x["reply"] == "Partial." and x["outcome"] == "partial" for x in two)


def test_the_seconds_of_a_generation_do_not_include_the_time_taken_to_read_swap(tmp_path):
    clock = Clock()

    def slow_swap():
        clock.t += 10.0   # a swap read that takes 10 s on this clock
        return (1000.0, 4096.0)

    out = tmp_path / "o.jsonl"
    code = rb.main(["--out", str(out), "--manifest", str(tmp_path / "m.json"), "--limit", "2"],
                   loader=lambda s: rb.Model(FakeGenerate(), {}), preflight=lambda cache_dir: tmp_path / "snapshot",
                   swap_reader=slow_swap, sleep=lambda s: None, clock=clock, log=io.StringIO())
    assert code == 0 and {x["seconds"] for x in jsonl(out)} == {0.5}


def test_the_prompt_the_model_gets_is_the_prompt_built_for_that_case_and_wording(tmp_path):
    gen = FakeGenerate()
    run_rb(tmp_path, gen, "--limit", "4")
    policy = (WA / "policy_small.md").read_text()
    cases = rb.build_cases()
    want = [rb.build_prompt(policy, c, w) for c in cases[:4] for w in wordings.WORDINGS]
    assert gen.prompts == want


def test_every_record_is_on_disk_before_the_next_generation_starts(tmp_path):
    out = tmp_path / "runtime_outputs.jsonl"
    seen = []

    def check(n):
        seen.append((n, len(out.read_text().splitlines()) if out.exists() else 0))

    run_rb(tmp_path, FakeGenerate(on_call=check), "--limit", "5")
    assert seen == [(n, n - 1) for n in range(1, 16)]   # before call n, n-1 lines are already readable from another handle


def test_one_log_line_per_generation_with_case_wording_outcome_seconds_and_swap(tmp_path):
    r = run_rb(tmp_path, FakeGenerate(lambda p: "deny"), "--limit", "3")
    lines = [l for l in r.log.splitlines() if l.startswith("[")]
    assert len(lines) == 9
    assert lines[0].startswith("[1/9] boundary-d1-std-customer sentence -> deny")
    assert "expected deny" in lines[0] and "0.50 s" in lines[0] and "swap 1000 MB" in lines[0]
    assert lines[8].startswith("[9/9] boundary-d1-flex-customer terse")
    assert "WRONG" in lines[3] and "ok" in lines[0]   # the second case (days 1, std, airline canceled) expects full


def test_an_invalid_reply_is_logged_as_invalid_and_still_counts_as_done(tmp_path):
    r = run_rb(tmp_path, FakeGenerate("I cannot say"), "--limit", "1")
    assert "invalid" in r.log and r.code == 0
    assert [x["outcome"] for x in jsonl(r.out)] == [None, None, None]


def test_limit_runs_the_first_n_cases_in_three_wordings(tmp_path):
    r = run_rb(tmp_path, FakeGenerate(), "--limit", "3")
    rows = jsonl(r.out)
    assert len(rows) == 9 and [x["case"] for x in rows][::3] == [c.id for c in rb.build_cases()[:3]]


def test_a_limit_above_the_number_of_cases_runs_them_all(tmp_path):
    assert len(jsonl(run_rb(tmp_path, FakeGenerate(), "--limit", "100000").out)) == TOTAL_PAIRS


@pytest.mark.parametrize("bad", ["0", "-2"])
def test_a_limit_that_is_not_a_positive_number_fails_with_a_clear_error_and_writes_nothing(tmp_path, capsys, bad):
    r = run_rb(tmp_path, FakeGenerate(), "--limit", bad)
    assert r.code == 1 and "--limit" in capsys.readouterr().err
    assert r.loads == [] and not r.out.exists() and not r.manifest.exists()


def test_a_limit_that_is_not_a_number_is_a_usage_error(tmp_path):
    with pytest.raises(SystemExit) as e:
        run_rb(tmp_path, FakeGenerate(), "--limit", "three")
    assert e.value.code == 2


def test_an_interrupted_run_resumes_without_duplicating_a_pair(tmp_path):
    first = FakeGenerate(interrupt_at=10)
    with pytest.raises(KeyboardInterrupt):
        run_rb(tmp_path, first)
    out = tmp_path / "runtime_outputs.jsonl"
    before = out.read_text()
    assert len(before.splitlines()) == 9
    second = FakeGenerate()
    r = run_rb(tmp_path, second)
    rows = jsonl(r.out)
    assert r.code == 0 and len(second.prompts) == TOTAL_PAIRS - 9 and len(rows) == TOTAL_PAIRS
    assert len({(x["case"], x["wording"]) for x in rows}) == TOTAL_PAIRS
    assert r.out.read_text().startswith(before)   # the first 9 lines are untouched


def test_a_run_that_is_already_complete_does_nothing_and_does_not_load_the_model(tmp_path):
    run_rb(tmp_path, FakeGenerate(), "--limit", "2")
    before = (tmp_path / "runtime_outputs.jsonl").read_bytes()
    manifest_before = (tmp_path / "runtime_manifest.json").read_bytes()
    r = run_rb(tmp_path, FakeGenerate(), "--limit", "2")
    assert r.code == 0 and r.loads == [] and "nothing to do" in r.log
    assert r.out.read_bytes() == before and r.manifest.read_bytes() == manifest_before


def test_a_smaller_limit_after_a_larger_one_does_nothing_and_a_larger_one_adds_only_the_new_cases(tmp_path):
    run_rb(tmp_path, FakeGenerate(), "--limit", "3")
    assert run_rb(tmp_path, FakeGenerate(), "--limit", "2").loads == []
    gen = FakeGenerate()
    run_rb(tmp_path, gen, "--limit", "5")
    assert len(gen.prompts) == 6 and len(jsonl(tmp_path / "runtime_outputs.jsonl")) == 15


def test_a_torn_last_line_from_a_killed_run_is_dropped_and_the_pair_is_done_again(tmp_path):
    run_rb(tmp_path, FakeGenerate(), "--limit", "1")
    out = tmp_path / "runtime_outputs.jsonl"
    good = out.read_text()
    out.write_text(good + '{"case": "boundary-d2-std-cust')   # no newline: the write was cut
    gen = FakeGenerate()
    r = run_rb(tmp_path, gen, "--limit", "2")
    assert r.code == 0 and "torn" in r.log
    rows = jsonl(r.out)
    assert len(rows) == 6 and len(gen.prompts) == 3 and r.out.read_text().startswith(good)
    assert len({(x["case"], x["wording"]) for x in rows}) == 6


def test_a_damaged_line_in_the_middle_stops_the_run_naming_the_line_and_leaves_the_file_alone(tmp_path, capsys):
    run_rb(tmp_path, FakeGenerate(), "--limit", "1")
    out = tmp_path / "runtime_outputs.jsonl"
    lines = out.read_text().splitlines()
    out.write_text("\n".join([lines[0], "{broken", lines[2]]) + "\n")
    before = out.read_bytes()
    r = run_rb(tmp_path, FakeGenerate(), "--limit", "2")
    assert r.code == 1 and "line 2" in capsys.readouterr().err and r.loads == [] and out.read_bytes() == before


def test_a_pair_that_appears_twice_stops_the_run(tmp_path, capsys):
    run_rb(tmp_path, FakeGenerate(), "--limit", "1")
    out = tmp_path / "runtime_outputs.jsonl"
    lines = out.read_text().splitlines()
    out.write_text("\n".join(lines + [lines[0]]) + "\n")
    r = run_rb(tmp_path, FakeGenerate(), "--limit", "2")
    err = capsys.readouterr().err
    assert r.code == 1 and "twice" in err and "boundary-d1-std-customer" in err and r.loads == []


@pytest.mark.parametrize("change, words", [({"case": "boundary-d99-std-customer"}, "known case"),
                                          ({"wording": "verbose"}, "wording"),
                                          ({"days": 5}, "state")])
def test_a_record_that_does_not_belong_to_this_run_stops_it(tmp_path, capsys, change, words):
    run_rb(tmp_path, FakeGenerate(), "--limit", "1")
    out = tmp_path / "runtime_outputs.jsonl"
    rows = jsonl(out)
    rows[0].update(change)
    out.write_text("\n".join(json.dumps(x) for x in rows) + "\n")
    r = run_rb(tmp_path, FakeGenerate(), "--limit", "2")
    assert r.code == 1 and words in capsys.readouterr().err and r.loads == []


def test_a_second_run_on_the_same_output_is_refused_while_the_first_holds_the_lock(tmp_path, capsys):
    out = tmp_path / "runtime_outputs.jsonl"
    with out.open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        r = run_rb(tmp_path, FakeGenerate(), "--limit", "1")
    assert r.code == 1 and "another run" in capsys.readouterr().err and r.loads == []
    assert out.read_text() == ""


# -- failures during a run

def test_one_failed_generation_is_logged_and_skipped_and_the_run_exits_3_then_resume_retries_it(tmp_path):
    r = run_rb(tmp_path, FakeGenerate(fail_at=[2]), "--limit", "2")
    assert r.code == 3 and "SKIP" in r.log and "boom 2" in r.log and len(jsonl(r.out)) == 5
    gen = FakeGenerate()
    r2 = run_rb(tmp_path, gen, "--limit", "2")
    assert r2.code == 0 and len(gen.prompts) == 1 and len(jsonl(r2.out)) == 6


def test_five_failures_in_a_row_stop_the_run(tmp_path, capsys):
    gen = FakeGenerate(fail_at=range(1, 100))
    r = run_rb(tmp_path, gen, "--limit", "10")
    assert r.code == 1 and len(gen.prompts) == 5 and "in a row" in capsys.readouterr().err
    assert jsonl(r.out) == []


def test_a_success_resets_the_count_of_failures_in_a_row(tmp_path):
    gen = FakeGenerate(fail_at=[1, 2, 3, 4, 6, 7, 8, 9])
    r = run_rb(tmp_path, gen, "--limit", "10")
    assert r.code == 3 and len(gen.prompts) == 30


# -- the manifest and the machine care

def test_the_manifest_is_written_with_swap_and_load_before_the_model_is_loaded(tmp_path):
    seen = {}

    def loader(snapshot):
        m = json.loads((tmp_path / "runtime_manifest.json").read_text())
        seen.update(m["runs"][0])
        return rb.Model(FakeGenerate(), {"torch": "9.9", "transformers": "8.8", "load_seconds": 2.0})

    r = run_rb(tmp_path, None, "--limit", "1", loader=loader)
    assert r.code == 0
    assert seen["swap_used_mb"] == 1000.0 and seen["swap_total_mb"] == 4096.0 and len(seen["load_average"]) == 3
    assert "torch" not in seen   # the versions are known only after the load


def test_the_manifest_names_the_model_path_versions_settings_prompt_and_policy(tmp_path):
    r = run_rb(tmp_path, FakeGenerate(), "--limit", "2")
    m = json.loads(r.manifest.read_text())
    assert m["model"] == "Qwen/Qwen3-1.7B" and m["model_path"] == str(tmp_path / "snapshot")
    s = m["settings"]
    assert (s["dtype"], s["enable_thinking"], s["do_sample"], s["max_new_tokens"], s["offline"]) == ("float32", False, False, 8, True)
    assert (s["random_seed"], s["random_cases"], s["boundary_cases"], s["cases"], s["generations"]) == (23, 500, 16, 516, 1548)
    assert s["wordings"] == ["sentence", "short", "terse"]
    assert m["policy_file"] == "policy_small.md" and m["policy_sha256"] == hashlib.sha256((WA / "policy_small.md").read_bytes()).hexdigest()
    assert "full, partial or deny" in m["prompt_template"]
    run = m["runs"][0]
    assert (run["torch"], run["transformers"], run["load_seconds"]) == ("0.0-fake", "0.0-fake", 1.5)
    assert (run["limit"], run["pairs_before"], run["pairs_todo"], run["written"], run["skipped"]) == (2, 0, 6, 6, 0)
    assert run["started_utc"].endswith("Z") and run["finished_utc"].endswith("Z") and run["exit_code"] == 0


def test_a_later_run_adds_an_entry_to_the_manifest_and_keeps_the_first(tmp_path):
    run_rb(tmp_path, FakeGenerate(), "--limit", "1")
    first = json.loads((tmp_path / "runtime_manifest.json").read_text())["runs"][0]
    run_rb(tmp_path, FakeGenerate(), "--limit", "3")
    runs = json.loads((tmp_path / "runtime_manifest.json").read_text())["runs"]
    assert len(runs) == 2 and runs[0] == first and runs[1]["pairs_before"] == 3 and runs[1]["written"] == 6


def test_a_manifest_that_is_not_json_stops_the_run_instead_of_being_replaced(tmp_path, capsys):
    (tmp_path / "runtime_manifest.json").write_text("not json")
    r = run_rb(tmp_path, FakeGenerate(), "--limit", "1")
    assert r.code == 1 and "runtime_manifest.json" in capsys.readouterr().err and r.loads == []
    assert (tmp_path / "runtime_manifest.json").read_text() == "not json"


@pytest.mark.parametrize("key, value", [("policy_sha256", "0" * 64), ("model_commit", "other"), ("prompt_template", "{policy}"),
                                       ("model", "Qwen/Qwen3-0.6B"), ("settings", {"max_new_tokens": 64})])
def test_a_manifest_written_for_other_settings_stops_the_run_and_is_left_alone(tmp_path, capsys, key, value):
    run_rb(tmp_path, FakeGenerate(), "--limit", "1")
    path = tmp_path / "runtime_manifest.json"
    m = json.loads(path.read_text())
    m[key] = value
    path.write_text(json.dumps(m))
    before, out_before = path.read_bytes(), (tmp_path / "runtime_outputs.jsonl").read_bytes()
    r = run_rb(tmp_path, FakeGenerate(), "--limit", "2")
    assert r.code == 1 and key.replace("_", " ") in capsys.readouterr().err and r.loads == []
    assert path.read_bytes() == before and (tmp_path / "runtime_outputs.jsonl").read_bytes() == out_before


def test_the_manifest_counts_invalid_replies_and_replies_that_match_the_policy(tmp_path):
    r = run_rb(tmp_path, FakeGenerate(lambda p: "deny" if "refund 1 day before" in p else "I cannot say"), "--limit", "2")
    run = json.loads(r.manifest.read_text())["runs"][0]
    # both cases are day 1, so the two sentence prompts answer "deny" and the other 4 replies are invalid; the first case
    # (standard fare, customer canceled) expects deny, the second (airline canceled) expects full
    assert (run["written"], run["invalid"], run["correct"], run["skipped"]) == (6, 4, 1, 0)


def test_a_run_that_stops_on_failures_records_the_skips_and_exit_code_1_in_the_manifest(tmp_path):
    r = run_rb(tmp_path, FakeGenerate(fail_at=range(1, 100)), "--limit", "10")
    run = json.loads(r.manifest.read_text())["runs"][0]
    assert (run["written"], run["skipped"], run["exit_code"]) == (0, 5, 1) and run["finished_utc"].endswith("Z")


def test_a_run_stopped_by_the_keyboard_still_closes_its_manifest_entry(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        run_rb(tmp_path, FakeGenerate(interrupt_at=4), "--limit", "5")
    run = json.loads((tmp_path / "runtime_manifest.json").read_text())["runs"][0]
    assert run["written"] == 3 and run["exit_code"] is None and "finished_utc" in run


def test_high_swap_makes_the_run_wait_and_the_wait_is_in_the_manifest(tmp_path):
    readings = iter([(4000.0, 4096.0)] * 2 + [(3000.0, 4096.0)] * 100000)
    sleeps = []
    r = run_rb(tmp_path, FakeGenerate(), "--limit", "1", swap=lambda: next(readings), sleeps=sleeps)
    assert r.code == 0 and sleeps == [60, 60] and "waiting" in r.log
    assert json.loads(r.manifest.read_text())["runs"][0]["swap_wait"]["waited_seconds"] == 120


def test_swap_that_stays_high_for_30_minutes_is_recorded_and_the_run_goes_on_and_says_so(tmp_path):
    sleeps = []
    r = run_rb(tmp_path, FakeGenerate(), "--limit", "1", swap=lambda: (4090.0, 4096.0), sleeps=sleeps)
    assert r.code == 0 and len(sleeps) == 30 and "going on" in r.log and len(jsonl(r.out)) == 3
    assert json.loads(r.manifest.read_text())["runs"][0]["swap_wait"]["gave_up"] is True


# -- the module itself

def test_runtime_baseline_py_loads_with_torch_made_unimportable():
    snippet = ("import sys, runpy; sys.modules['torch'] = None; ns = runpy.run_path(sys.argv[1]); "
               "print(ns['MODEL_ID'], ns['MAX_NEW_TOKENS'], ns['RANDOM_SEED'])")
    r = subprocess.run([sys.executable, "-I", "-c", snippet, str(WA / "runtime_baseline.py")], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and r.stdout.split() == ["Qwen/Qwen3-1.7B", "8", "23"], r.stderr


def test_runtime_baseline_py_help_names_the_options():
    r = subprocess.run([sys.executable, "-I", str(WA / "runtime_baseline.py"), "--help"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "--limit" in r.stdout and "--cache-dir" in r.stdout


def test_runtime_baseline_py_never_prints_the_environment_or_a_command_line():
    src = (WA / "runtime_baseline.py").read_text()
    for forbidden in ("os.environ[", "os.environ.items", "getenv", "sys.argv", "printenv", "pgrep", "ps -"):
        assert forbidden not in src.replace("os.environ.setdefault", ""), forbidden


# ---------------------------------------------------------------- probe_summary.py: the 3-case probe and the 240-minute rule (task 2.2)

probe_summary = load("wa_probe_summary", "probe_summary.py")


def probe_rec(case="boundary-d1-std-customer", wording="sentence", seconds=10.0, outcome="full", expected="deny", **extra):
    rec = {"case": case, "kind": "boundary", "days": 1, "flex": False, "airline": False, "wording": wording, "expected": expected,
           "reply": "full", "outcome": outcome, "prompt_tokens": 444, "new_tokens": 2, "hit_limit": False, "seconds": seconds,
           "swap_used_mb": 4000.0}
    rec.update(extra)
    return rec


def probe_recs(seconds):
    names = list(wordings.WORDINGS)
    return [probe_rec(case=f"c{i // 3}", wording=names[i % 3], seconds=s) for i, s in enumerate(seconds)]


def write_jsonl(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def test_the_projection_is_the_mean_seconds_times_1548_over_60():
    out = probe_summary.summarize(probe_recs([10, 20, 30]))
    assert out["total_generations"] == 1548 == len(rb.build_cases()) * len(rb.WORDING_NAMES)
    assert out["seconds_per_generation"] == {"mean": 20.0, "median": 20.0, "min": 10.0, "max": 30.0}
    assert out["projected_minutes"] == 516.0  # 20 s x 1548 / 60
    assert out["projected_minutes_at_fastest"] == 258.0  # 10 s x 1548 / 60


def test_the_median_is_not_the_mean():
    out = probe_summary.summarize(probe_recs([1, 2, 100]))
    assert out["seconds_per_generation"]["median"] == 2.0 and out["seconds_per_generation"]["mean"] == pytest.approx(34.333, abs=1e-3)


def test_above_240_minutes_the_decision_is_stop_and_below_it_is_launch():
    over = probe_summary.summarize(probe_recs([10, 10, 10]))   # 258 minutes
    under = probe_summary.summarize(probe_recs([9, 9, 9]))     # 232.2 minutes
    assert (over["over_limit"], over["decision"]) == (True, "stop")
    assert (under["over_limit"], under["decision"]) == (False, "launch")
    assert under["projected_minutes"] == 232.2 and over["limit_minutes"] == 240


def test_exactly_240_minutes_is_not_above_the_limit_and_the_decision_uses_the_unrounded_number():
    on_line = probe_summary.summarize(probe_recs([240.0]), total=60)       # 240 s x 60 / 60 = 240 minutes
    just_over = probe_summary.summarize(probe_recs([240.0001]), total=60)  # 240.0001 minutes, which rounds to 240.0
    assert on_line["projected_minutes"] == 240.0 and on_line["over_limit"] is False and on_line["decision"] == "launch"
    assert just_over["projected_minutes"] == 240.0 and just_over["over_limit"] is True and just_over["decision"] == "stop"


def test_the_allowed_seconds_per_generation_is_what_the_limit_needs():
    out = probe_summary.summarize(probe_recs([10]))
    assert out["seconds_per_generation_allowed"] == pytest.approx(240 * 60 / 1548, abs=1e-3)


def test_replies_are_counted_by_outcome_invalid_and_matching_the_policy():
    recs = [probe_rec(outcome="full", expected="deny"), probe_rec(wording="short", outcome="full", expected="full"),
            probe_rec(wording="terse", outcome=None, expected="partial", reply="maybe"),
            probe_rec(case="c1", outcome="deny", expected="deny")]
    out = probe_summary.summarize(recs)
    assert out["probe_generations"] == 4
    assert out["invalid_replies"] == 1 and out["matching_policy"] == 2
    assert out["outcomes"] == {"full": 2, "partial": 0, "deny": 1, "invalid": 1}


def test_the_raw_records_are_kept_verbatim_so_deleting_the_probe_lines_loses_nothing():
    recs = probe_recs([11.5, 12.5, 13.5])
    assert probe_summary.summarize(recs)["generations"] == recs


def test_summarize_refuses_no_records():
    with pytest.raises(probe_summary.ProbeError, match="no generations"):
        probe_summary.summarize([])


@pytest.mark.parametrize("bad", [0, -1.0, float("nan"), float("inf"), True, "12", None])
def test_summarize_refuses_a_seconds_value_that_is_not_a_positive_finite_number(bad):
    with pytest.raises(probe_summary.ProbeError, match="seconds"):
        probe_summary.summarize([probe_rec(seconds=bad)])


def test_summarize_refuses_a_record_with_no_seconds():
    rec = probe_rec()
    del rec["seconds"]
    with pytest.raises(probe_summary.ProbeError, match="seconds"):
        probe_summary.summarize([rec])


def test_summarize_refuses_a_pair_that_appears_twice():
    with pytest.raises(probe_summary.ProbeError, match="twice"):
        probe_summary.summarize([probe_rec(), probe_rec()])


def test_load_records_names_the_line_of_a_damaged_file(tmp_path):
    p = tmp_path / "o.jsonl"
    p.write_text(json.dumps(probe_rec()) + "\n{not json\n", encoding="utf-8")
    with pytest.raises(probe_summary.ProbeError, match="line 2"):
        probe_summary.load_records(p)
    p.write_text("[1, 2]\n", encoding="utf-8")
    with pytest.raises(probe_summary.ProbeError, match="line 1"):
        probe_summary.load_records(p)


def test_load_records_skips_blank_lines_and_refuses_a_missing_file(tmp_path):
    p = tmp_path / "o.jsonl"
    p.write_text("\n" + json.dumps(probe_rec()) + "\n\n", encoding="utf-8")
    assert probe_summary.load_records(p) == [probe_rec()]
    with pytest.raises(probe_summary.ProbeError, match="nope.jsonl"):
        probe_summary.load_records(tmp_path / "nope.jsonl")


def run_probe_main(tmp_path, seconds, manifest=None, extra=()):
    outputs, out = tmp_path / "o.jsonl", tmp_path / "probe.json"
    write_jsonl(outputs, probe_recs(seconds))
    argv = ["--outputs", str(outputs), "--out", str(out), "--manifest", str(manifest or tmp_path / "no_manifest.json"), *extra]
    return probe_summary.main(argv), out


def test_main_writes_the_probe_file_and_says_stop_with_the_number(tmp_path, capsys):
    code, out = run_probe_main(tmp_path, [40, 50, 60])
    data = json.loads(out.read_text())
    assert code == 0 and data["projected_minutes"] == 1290.0 and data["decision"] == "stop"
    said = capsys.readouterr().out
    assert "1290.0" in said and "stop" in said and "240" in said


def test_main_says_launch_when_the_projection_is_under_the_limit(tmp_path, capsys):
    code, out = run_probe_main(tmp_path, [5, 5, 5])
    assert code == 0 and json.loads(out.read_text())["decision"] == "launch" and "launch" in capsys.readouterr().out


def test_main_copies_the_machine_state_from_the_last_manifest_run(tmp_path):
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({"runs": [{"load_average": [1, 2, 3], "swap_used_mb": 1.0, "swap_total_mb": 9.0, "threads": 2},
                                              {"load_average": [15.4, 24.6, 25.5], "swap_used_mb": 2399.75, "swap_total_mb": 4096.0,
                                               "threads": 2, "torch": "2.2.2"}]}), encoding="utf-8")
    _, out = run_probe_main(tmp_path, [10, 10, 10], manifest=manifest)
    assert json.loads(out.read_text())["machine"] == {"load_average": [15.4, 24.6, 25.5], "swap_used_mb": 2399.75,
                                                       "swap_total_mb": 4096.0, "threads": 2}


def test_main_without_a_manifest_records_no_machine_state(tmp_path):
    _, out = run_probe_main(tmp_path, [10, 10, 10])
    assert json.loads(out.read_text())["machine"] is None


def test_main_with_a_manifest_that_is_not_json_exits_2_and_writes_nothing(tmp_path, capsys):
    manifest = tmp_path / "m.json"
    manifest.write_text("{oops", encoding="utf-8")
    code, out = run_probe_main(tmp_path, [10, 10, 10], manifest=manifest)
    assert code == 2 and not out.exists() and "m.json" in capsys.readouterr().err


def test_main_with_a_missing_outputs_file_exits_2_names_it_and_writes_nothing(tmp_path, capsys):
    out = tmp_path / "probe.json"
    code = probe_summary.main(["--outputs", str(tmp_path / "gone.jsonl"), "--out", str(out), "--manifest", str(tmp_path / "m.json")])
    assert code == 2 and not out.exists() and "gone.jsonl" in capsys.readouterr().err


def test_main_with_an_empty_outputs_file_exits_2_and_leaves_an_existing_result_alone(tmp_path, capsys):
    outputs, out = tmp_path / "o.jsonl", tmp_path / "probe.json"
    outputs.write_text("", encoding="utf-8")
    out.write_text("KEEP", encoding="utf-8")
    code = probe_summary.main(["--outputs", str(outputs), "--out", str(out), "--manifest", str(tmp_path / "m.json")])
    assert code == 2 and out.read_text() == "KEEP" and "no generations" in capsys.readouterr().err


def test_main_with_an_unwritable_output_path_exits_2(tmp_path, capsys):
    outputs = tmp_path / "o.jsonl"
    write_jsonl(outputs, probe_recs([10]))
    code = probe_summary.main(["--outputs", str(outputs), "--out", str(tmp_path / "no_dir" / "p.json"), "--manifest", str(tmp_path / "m.json")])
    assert code == 2 and "cannot write" in capsys.readouterr().err


def test_main_takes_the_limit_and_the_total_from_the_command_line(tmp_path):
    _, out = run_probe_main(tmp_path, [10, 10, 10], extra=["--generations", "60", "--limit-minutes", "5"])
    data = json.loads(out.read_text())
    assert data["total_generations"] == 60 and data["projected_minutes"] == 10.0 and data["limit_minutes"] == 5 and data["decision"] == "stop"


def test_main_refuses_a_limit_or_total_that_is_not_positive(tmp_path, capsys):
    code, out = run_probe_main(tmp_path, [10], extra=["--generations", "0"])
    assert code == 2 and not out.exists() and "--generations" in capsys.readouterr().err
    code, out = run_probe_main(tmp_path, [10], extra=["--limit-minutes", "-3"])
    assert code == 2 and not out.exists() and "--limit-minutes" in capsys.readouterr().err


def test_the_committed_probe_agrees_with_its_own_raw_records_and_the_stop_file_follows_the_rule():
    probe_file = WA / "runtime_probe.json"
    assert probe_file.is_file(), "task 2.2 writes runtime_probe.json"
    data = json.loads(probe_file.read_text())
    again = probe_summary.summarize(data["generations"], total=data["total_generations"], limit_minutes=data["limit_minutes"])
    assert {k: v for k, v in again.items() if k != "machine"} == {k: v for k, v in data.items() if k != "machine"}
    assert isinstance(data["projected_minutes"], float)
    assert (WA / "STOP.md").exists() == (data["projected_minutes"] > data["limit_minutes"])


def test_probe_summary_py_loads_with_torch_made_unimportable():
    snippet = "import sys, runpy; sys.modules['torch'] = None; ns = runpy.run_path(sys.argv[1]); print(ns['LIMIT_MINUTES'])"
    r = subprocess.run([sys.executable, "-I", "-c", snippet, str(WA / "probe_summary.py")], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and r.stdout.split() == ["240"], r.stderr


def test_probe_summary_py_never_prints_the_environment_or_a_command_line():
    src = (WA / "probe_summary.py").read_text()
    for forbidden in ("os.environ", "getenv", "sys.argv", "printenv", "pgrep", "ps -"):
        assert forbidden not in src, forbidden


# ---------------------------------------------------------------- the write-up (task 4.1)

RESULTS_MD = ROOT / "data" / "results" / "RESULTS_workflow_authoring.md"
README_MD = WA / "README.md"
BRITISH_SPELLING = re.compile(
    r"\b(?:generalis|normalis|optimis|recognis|summaris|organis|analys|minimis|maximis)(?:e|es|ed|ing|ation)\b|"
    r"behaviour|colour|labelled|favour|\bcentre\b|\bprogramme\b|\bgrey\b",
    re.IGNORECASE,
)
# Numbers the summary must carry exactly as the result files write them: (file, key path).
CHECKED_NUMBERS = [
    ("flow_results.json", ("states",)),
    ("flow_results.json", ("flow_sha256",)),
    ("runtime_probe.json", ("seconds_per_generation", "mean")),
    ("runtime_probe.json", ("seconds_per_generation", "median")),
    ("runtime_probe.json", ("seconds_per_generation", "min")),
    ("runtime_probe.json", ("seconds_per_generation", "max")),
    ("runtime_probe.json", ("projected_minutes",)),
    ("runtime_probe.json", ("projected_minutes_at_fastest",)),
    ("runtime_probe.json", ("seconds_per_generation_allowed",)),
]


def wa_json(name, *path):
    value = json.loads((WA / name).read_text(encoding="utf-8"))
    for key in path:
        value = value[key]
    return value


def write_up_texts():
    return {"RESULTS_workflow_authoring.md": RESULTS_MD.read_text(encoding="utf-8"),
            "README.md": README_MD.read_text(encoding="utf-8")}


def test_the_results_summary_and_the_readme_exist_and_are_not_empty():
    for path in (RESULTS_MD, README_MD):
        assert path.is_file(), f"{path} is missing"
        assert len(path.read_text(encoding="utf-8")) > 2000, f"{path} is too short to be the write-up"


def test_both_files_name_the_model_id_exactly_as_the_authoring_log_returned_it():
    ids = set()
    for line in (WA / "author_log.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            ids.update(json.loads(line)["model_ids"])
    assert ids, "author_log.jsonl names no model id"
    for name, text in write_up_texts().items():
        for model_id in ids:
            assert f"`{model_id}`" in text, f"{name} does not name `{model_id}`"


@pytest.mark.parametrize("name,path", CHECKED_NUMBERS, ids=lambda v: v if isinstance(v, str) else ".".join(v))
def test_a_number_in_the_results_file_appears_verbatim_in_the_summary(name, path):
    value = wa_json(name, *path)
    text = RESULTS_MD.read_text(encoding="utf-8")
    assert re.search(rf"(?<![\w.]){re.escape(str(value))}(?![\w])", text), f"{name} {'.'.join(path)} = {value!r} is not in the summary"


def test_at_least_five_distinct_numbers_of_at_least_three_digits_are_checked():
    values = {str(wa_json(n, *p)) for n, p in CHECKED_NUMBERS}
    assert len([v for v in values if sum(c.isdigit() for c in v) >= 3]) >= 5


def test_the_summary_reports_the_exhaustive_result_with_its_denominator_and_the_mutation_check():
    text = RESULTS_MD.read_text(encoding="utf-8")
    flow_results = wa_json("flow_results.json")
    assert f"{flow_results['disagreements']} of {flow_results['states']}" in text
    assert f"{flow_results['boundary']['disagreements']} of {flow_results['boundary']['combinations']}" in text
    assert flow_results["mutation_disagreements"] > 0 and "d14" in text and "13" in text


def test_the_dropped_tasks_are_reported_with_their_reason_not_omitted():
    text = RESULTS_MD.read_text(encoding="utf-8")
    plan = (ROOT / "docs" / "workflow_authoring_plan.md").read_text(encoding="utf-8")
    for task in ("2.3", "3.1"):
        assert re.search(rf"^- \[~\] {re.escape(task)} ", plan, re.MULTILINE), f"plan no longer drops {task}"
        assert task in text, f"the summary does not mention dropped task {task}"
    assert "240" in text and str(wa_json("runtime_probe.json", "projected_minutes")) in text
    assert "STOP.md" in text and "has no result" in text.lower()


def test_the_summary_says_the_runtime_baseline_is_the_small_model_tier_and_the_probe_is_no_accuracy_result():
    text = " ".join(RESULTS_MD.read_text(encoding="utf-8").split())
    assert "small-model tier" in text and "not an LLM-tier model" in text
    assert "not an accuracy result" in text


def test_the_summary_lists_each_limit_the_plan_names():
    text = " ".join(RESULTS_MD.read_text(encoding="utf-8").split()).lower()
    for phrase in ("one policy", "five rules", "one authoring model", "one run", "1.7-billion-parameter",
                   "wordings written by us", "business's intent"):
        assert phrase in text, f"the limit '{phrase}' is missing"


def test_the_summary_gives_a_status_to_each_of_the_three_benefits():
    text = RESULTS_MD.read_text(encoding="utf-8")
    for n in (1, 2, 3):
        assert re.search(rf"^#+ .*Result {n}\b", text, re.MULTILINE), f"no heading for result {n}"


def test_the_readme_commit_table_names_real_commits_that_touched_the_files():
    rows = re.findall(r"^\| `([\w./-]+)` \| `([0-9a-f]{7,40})` \|", README_MD.read_text(encoding="utf-8"), re.MULTILINE)
    assert len(rows) >= 10, rows
    for name, sha in rows:
        assert (WA / name).is_file(), f"{name} is not in the folder"
        log = subprocess.run(["git", "log", "--format=%H", "--", str(WA / name)], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
        assert any(h.startswith(sha) for h in log), f"{sha} did not touch {name}"


def test_the_readme_lists_every_tracked_file_of_the_folder():
    tracked = subprocess.run(["git", "ls-files", str(WA)], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    text = README_MD.read_text(encoding="utf-8")
    missing = [Path(t).name for t in tracked if Path(t).name != "README.md" and f"`{Path(t).name}`" not in text]
    assert not missing, f"README.md does not name {missing}"


def test_the_write_up_has_no_em_dash_no_british_spelling_and_no_home_path():
    for name, text in write_up_texts().items():
        assert "—" not in text and "–" not in text, f"{name} holds a dash that is not a hyphen"
        assert not BRITISH_SPELLING.search(text), f"{name}: {BRITISH_SPELLING.search(text).group(0)}"
        assert "/Users/" not in text, f"{name} holds a home-directory path"


def test_the_write_up_never_asks_for_git_add_all_and_prints_no_command_line_flag():
    for name, text in write_up_texts().items():
        for forbidden in ("git add -A", "git add .", "pgrep -lf", "pgrep -f", "ps aux", "printenv"):
            assert forbidden not in text, f"{name}: {forbidden}"


def test_the_mutation_table_rows_equal_mutations_tried_in_flow_results():
    text = RESULTS_MD.read_text(encoding="utf-8")
    tries = wa_json("flow_results.json", "mutations_tried")
    assert len(tries) == 4
    for m in tries:
        row = f"| `{m['node']}`, {m['threshold_before']} days | {m['threshold_after']} | {m['disagreements']} |"
        assert row in text, f"the summary has no row {row!r}"
    assert wa_json("flow_results.json", "mutation_disagreements") == 1 and "1 differing state" in text


def test_every_commit_hash_in_the_summary_is_a_real_commit():
    hashes = re.findall(r"`([0-9a-f]{7,40})`", RESULTS_MD.read_text(encoding="utf-8"))
    hashes = [h for h in hashes if len(h) < 64]  # the 64-character SHA-256 of the flow is a file hash, not a commit
    assert len(hashes) >= 6, hashes
    for h in hashes:
        out = subprocess.run(["git", "cat-file", "-t", h], cwd=ROOT, capture_output=True, text=True)
        assert out.returncode == 0 and out.stdout.strip() == "commit", f"{h} is not a commit"
