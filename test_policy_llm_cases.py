"""Tests for policy_llm_cases.py: the 300 refund cases and the one prompt of the policy study.

These tests run notebook 07's own rule cells through Z3, so they need `z3-solver` (it is in requirements.txt).
The notebook is read, never written.
"""
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

import meridian as m
import policy_llm_cases as pc

ROOT = Path(__file__).parent
SCRIPT = ROOT / "policy_llm_cases.py"
OUT = ROOT / "data" / "results" / "26_policy_llm"


@pytest.fixture(scope="module")
def nb():
    return pc.load_notebook()


@pytest.fixture(scope="module")
def cases(nb):
    return pc.build_cases(nb)


def test_the_notebook_rules_load_with_five_rules_and_three_outcomes(nb):
    assert len(nb.policy) == 5
    assert {rule[2] for rule in nb.policy} == set(pc.OUTCOMES)
    assert nb.policy[0][0].startswith("R1")


def test_there_are_300_cases_with_ids_in_order(cases):
    assert len(cases) == 300
    assert [c["id"] for c in cases] == list(range(300))


def test_every_threshold_value_has_at_least_ten_cases_where_the_airline_did_not_cancel(cases):
    counts = pc.threshold_counts(cases)
    assert len(counts) == 8
    assert set(counts) == {(d, f) for d in (1, 2, 13, 14) for f in (False, True)}
    assert min(counts.values()) >= 10, counts


def test_plain_outcome_equals_the_z3_outcome_on_all_300(nb, cases):
    for c in cases:
        facts = dict(days=c["days"], flex=c["flex"], airline=c["airline"])
        allowed = [o for o in pc.OUTCOMES if nb.check(facts, o)[0] == "allowed"]
        assert allowed == [c["plain"]], (c["id"], facts)


def test_the_plain_function_is_the_notebooks_for_the_boundary_days(nb):
    assert nb.plain(dict(days=1, flex=True, airline=False)) == "deny"
    assert nb.plain(dict(days=2, flex=True, airline=False)) == "full"
    assert nb.plain(dict(days=2, flex=False, airline=False)) == "partial"
    assert nb.plain(dict(days=13, flex=False, airline=False)) == "partial"
    assert nb.plain(dict(days=14, flex=False, airline=False)) == "full"
    assert nb.plain(dict(days=0, flex=False, airline=True)) == "full"


def test_the_generator_prefix_is_what_the_notebook_draws_after_its_seed(cases):
    random.seed(m.SEED)  # the notebook's own lines, in the notebook's order
    sample = [dict(days=random.randint(0, 60), flex=random.random() < 0.3, airline=random.random() < 0.15) for _ in range(5000)]
    drawn = [c for c in cases if c["source"] == "generator"]
    keep = {(c["days"], c["flex"], c["airline"]) for c in drawn}
    prefix = {(s["days"], s["flex"], s["airline"]) for s in sample[:len(drawn)]}
    assert len(drawn) > 150
    assert keep == prefix
    assert pc.generator_draws(5000) == sample


def test_top_up_cases_are_only_threshold_cases_with_no_airline_cancellation(cases):
    top = [c for c in cases if c["source"] == "top-up"]
    assert top and len(top) + sum(c["source"] == "generator" for c in cases) == 300
    assert all(not c["airline"] and c["days"] in (1, 2, 13, 14) for c in top)


def test_the_first_twenty_cases_mix_both_sources(cases):
    assert {c["source"] for c in cases[:20]} == {"generator", "top-up"}


def test_building_twice_gives_identical_bytes(nb):
    assert pc.cases_bytes(pc.build_cases(nb)) == pc.cases_bytes(pc.build_cases(nb))


@pytest.mark.parametrize("days,flex,airline,expected", [
    (5, False, False, "The customer cancelled a standard fare booking 5 days before departure."),
    (1, True, False, "The customer cancelled a flexible fare booking 1 day before departure."),
    (0, False, True, "The airline cancelled a standard fare booking 0 days before departure."),
])
def test_case_sentence(days, flex, airline, expected):
    assert pc.case_sentence(days, flex, airline) == expected


@pytest.mark.parametrize("args", [(-1, False, False), (2.5, False, False), (True, False, False), ("3", False, False), (3, 1, False), (3, False, None)])
def test_case_sentence_rejects_bad_facts_with_a_clear_message(args):
    with pytest.raises(ValueError, match="must be"):
        pc.case_sentence(*args)


def test_prompt_holds_every_rule_name_once_then_the_case_then_the_question(nb):
    template = pc.render_prompt_template(nb.policy)
    for name, _cond, _o in nb.policy:
        assert template.count(name) == 1
    assert template.index(nb.policy[0][0]) < template.index("{case}") < template.index(pc.INSTRUCTION)
    assert template.rstrip().endswith("Answer with one word: full, partial or deny.")
    filled = pc.fill_prompt(template, "The customer cancelled a standard fare booking 5 days before departure.")
    assert "{case}" not in filled and "5 days before departure" in filled


def test_a_rule_name_with_a_brace_is_refused(nb):
    with pytest.raises(pc.UserError, match="brace"):
        pc.render_prompt_template([("R1 {oops}", None, "full")])


def test_too_few_cases_for_the_threshold_counts_is_refused(nb):
    with pytest.raises(pc.UserError, match="cannot hold"):
        pc.build_cases(nb, n=79)


def test_a_small_but_feasible_set_still_meets_the_counts(nb):
    small = pc.build_cases(nb, n=80)
    assert len(small) == 80 and min(pc.threshold_counts(small).values()) >= 10


def test_a_solver_that_disagrees_with_plain_is_caught(nb, cases):
    class Wrong:
        plain = staticmethod(nb.plain)
        check = staticmethod(lambda facts, proposed: ("allowed", [], 0.0))
    with pytest.raises(pc.UserError, match="Z3 allows"):
        pc.verify_with_solver(Wrong, cases[:3])


def test_missing_notebook_is_a_clear_error(tmp_path):
    with pytest.raises(pc.UserError, match="cannot read notebook"):
        pc.load_notebook(tmp_path / "nope.ipynb")


def test_a_notebook_without_the_rule_cell_is_a_clear_error(tmp_path):
    bad = tmp_path / "bad.ipynb"
    bad.write_text(json.dumps({"cells": [{"cell_type": "code", "source": ["x = 1\n"]}]}))
    with pytest.raises(pc.UserError, match="POLICY = \\["):
        pc.load_notebook(bad)


def test_written_files_match_a_rebuild_and_the_hashes_in_the_meta_file():
    """Run `python policy_llm_cases.py` first; the files are committed, so they exist."""
    meta = json.loads((OUT / "cases.meta.json").read_text())
    rows = [json.loads(line) for line in (OUT / "cases.jsonl").read_text().splitlines()]
    assert len(rows) == 300
    assert hashlib.sha256((OUT / "cases.jsonl").read_bytes()).hexdigest() == meta["cases_sha256"]
    assert hashlib.sha256((OUT / "prompt.txt").read_bytes()).hexdigest() == meta["prompt_sha256"]
    assert hashlib.sha256((ROOT / "07_policy_check.ipynb").read_bytes()).hexdigest() == meta["notebook_sha256"]
    assert meta["z3_agrees_on"] == 300 and min(meta["threshold_counts"].values()) >= 10
    assert pc.check_all(pc.build_all(), OUT) == []


def test_the_script_check_mode_passes_and_a_bad_notebook_exits_1(tmp_path):
    ok = subprocess.run([sys.executable, str(SCRIPT), "--check"], capture_output=True, text=True, cwd=ROOT)
    assert ok.returncode == 0, ok.stderr
    assert ok.stdout.startswith("ok:")
    bad = subprocess.run([sys.executable, str(SCRIPT), "--notebook", str(tmp_path / "none.ipynb"), "--out", str(tmp_path / "o")],
                         capture_output=True, text=True, cwd=ROOT)
    assert bad.returncode == 1
    assert bad.stderr.startswith("error: cannot read notebook")
    assert "Traceback" not in bad.stderr
    assert not (tmp_path / "o").exists()
