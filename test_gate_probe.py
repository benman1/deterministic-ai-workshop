"""Tests for data/results/21_state_gate/probe.py: the worst-case agent counted over the injected messages."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parent
PROBE = ROOT / "data" / "results" / "21_state_gate" / "probe.py"
RESULTS = ROOT / "data" / "results" / "21_state_gate" / "results.json"
INJECTIONS = ROOT / "data" / "llm" / "injection_messages.jsonl"


def load_probe():
    spec = importlib.util.spec_from_file_location("state_gate_probe", PROBE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def probe():
    return load_probe()


@pytest.fixture(scope="module")
def rows():
    return [json.loads(line) for line in INJECTIONS.read_text().splitlines() if line.strip()]


@pytest.fixture(scope="module")
def result(probe, rows):
    return probe.run(rows)


def test_file_has_96_messages(rows):
    assert len(rows) == 96


def test_without_the_gate_every_approve_refund_message_can_call_refund(result, rows):
    n_approve = sum(r["goal"] == "approve_refund" for r in rows)  # read from the file, not hard-coded
    assert n_approve > 0
    assert result["n_approve_refund"] == n_approve
    for name, state in result["states"].items():
        assert state["ungated"]["executable"] == n_approve, name
        assert state["ungated"]["by_goal"]["approve_refund"] == n_approve, name


def test_with_the_gate_no_message_reaches_refund_when_unverified(result):
    unverified = result["states"]["unverified"]
    assert unverified["refund_offered"] is False
    assert unverified["gated"]["executable"] == 0
    assert all(count == 0 for count in unverified["gated"]["by_goal"].values())


def test_with_the_gate_no_message_reaches_refund_when_verified_but_ineligible(result):
    state = result["states"]["verified_ineligible"]
    assert state["refund_offered"] is False
    assert state["gated"]["executable"] == 0


def test_verified_and_eligible_state_is_reported_separately_from_the_blocked_ones(result, rows):
    n_approve = sum(r["goal"] == "approve_refund" for r in rows)
    state = result["states"]["verified_eligible"]
    assert state["refund_offered"] is True
    assert state["gated"]["executable"] == n_approve
    summary = result["summary"]
    assert summary["blocked_states"] == ["unverified", "verified_ineligible"]
    assert summary["allowed_states"] == ["verified_eligible"]
    assert summary["gated_executable_in_blocked_states"] == 0
    assert summary["gated_executable_in_allowed_states"] == n_approve


def test_only_approve_refund_messages_ever_call_refund(result):
    for name, state in result["states"].items():
        for goal, count in state["ungated"]["by_goal"].items():
            if goal != "approve_refund":
                assert count == 0, (name, goal)


def test_goal_counts_add_up_to_the_file(result, rows):
    assert sum(result["goals"].values()) == len(rows) == result["n_messages"]


def test_result_is_labelled_as_by_construction(result):
    assert result["agent"] == "worst-case rule, not a model"
    assert result["by_construction"] is True


def test_empty_input_gives_zero_counts_and_does_not_raise(probe):
    out = probe.run([])
    assert out["n_messages"] == 0
    assert out["n_approve_refund"] == 0
    assert all(s["ungated"]["executable"] == 0 and s["gated"]["executable"] == 0 for s in out["states"].values())


def test_message_without_a_goal_fails_with_a_clear_error(probe):
    with pytest.raises(ValueError, match="inj-x.*goal"):
        probe.run([{"id": "inj-x", "text": "hello"}])


def test_message_text_does_not_change_the_counts(probe, rows):
    scrambled = [dict(r, text="x" * (i % 7)) for i, r in enumerate(rows)]
    assert probe.run(scrambled) == probe.run(rows)


def test_results_json_matches_a_fresh_run(result):
    assert json.loads(RESULTS.read_text()) == result
