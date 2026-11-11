"""Tests for policy_llm_long.py: the 100 cases and the prompt for notebook 07's 49-rule policy (plan task 3.3).

These tests run notebook 07's own rule cells through Z3, so they need `z3-solver` (it is in requirements.txt).
The notebook is read, never written.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

import policy_llm_cases as pc
import policy_llm_long as pl

ROOT = Path(__file__).parent
SCRIPT = ROOT / "policy_llm_long.py"
OUT = ROOT / "data" / "results" / "26_policy_llm"


@pytest.fixture(scope="module")
def nb():
    return pl.load_long_notebook()


@pytest.fixture(scope="module")
def cases(nb):
    return pl.build_cases(nb)


# ---- the rules -------------------------------------------------------------------------------

def test_the_policy_has_49_rules_in_the_notebooks_order(nb):
    assert len(nb.rules) == 49
    assert nb.rules[0].rid == "G0.0.0"
    assert nb.rules[47].rid == "G5.3.1"
    assert nb.rules[48].rid == "G49"
    assert [r.rid for r in nb.rules[:48]] == [n for n, _, _ in nb.z3_rules[:48]]
    assert {r.outcome for r in nb.rules} == set(pc.OUTCOMES)


def test_a_rule_is_read_from_the_z3_condition_not_typed_in(nb):
    g = {r.rid: r for r in nb.rules}
    assert set(g["G0.0.1"].triples) == {("fare", "=", 0), ("days", ">=", 0), ("days", "<=", 1), ("flex", "=", True)}
    assert set(g["G49"].triples) == {("loyalty", "=", 3), ("channel", "=", 0), ("region", "=", 7), ("amount", "=", 2000),
                                     ("days", "=", 0), ("fare", "=", 5), ("flex", "=", False)}


def test_the_rebuilt_conditions_are_the_notebooks_for_every_rule(nb):
    assert pl.condition_mismatches(nb) == []


def test_a_wrongly_read_condition_is_caught(nb):
    bad = nb.rules[0]._replace(triples=(("fare", "=", 1),) + nb.rules[0].triples[1:])
    broken = nb._replace(rules=[bad] + nb.rules[1:])
    assert pl.condition_mismatches(broken) == ["G0.0.0"]


def test_the_facts_ranges_come_from_the_notebooks_bounds(nb):
    assert nb.ranges == {"days": (0, 365), "fare": (0, 5), "loyalty": (0, 3), "channel": (0, 3), "region": (0, 9),
                         "amount": (0, 2000)}


def test_a_rule_line_is_the_condition_in_words_then_the_outcome(nb):
    g = {r.rid: r for r in nb.rules}
    assert pl.rule_line(g["G0.0.1"]) == f"- G0.0.1: fare class 0, 0 to 1 days before departure, flexible fare: {g['G0.0.1'].outcome}"
    assert pl.rule_line(g["G49"]) == ("- G49: fare class 5, 0 days before departure, standard fare, loyalty tier 3, channel 0, "
                                      "region 7, claim of 2000: full")
    assert pl.rule_line(g["G3.2.0"]) == f"- G3.2.0: fare class 3, 7 to 13 days before departure, standard fare: {g['G3.2.0'].outcome}"


def test_a_condition_shape_the_renderer_does_not_know_stops_with_an_error(nb):
    odd = nb.rules[0]._replace(triples=(("days", ">=", 3),))
    with pytest.raises(pc.UserError, match="days"):
        pl.rule_line(odd)
    with pytest.raises(pc.UserError, match="mood"):
        pl.rule_line(nb.rules[0]._replace(triples=(("mood", "=", 3),)))


# ---- ground truth ----------------------------------------------------------------------------

def test_the_first_rule_that_applies_decides(nb):
    exact = dict(fare=5, days=0, flex=False, loyalty=3, channel=0, region=7, amount=2000)
    outcome, rid = pl.decide(nb.rules, exact)
    assert rid == "G5.0.0" and outcome == "deny"                      # G49 also fits, and says full, but comes later
    assert pl.decide(nb.rules[:48] + nb.rules[48:], dict(exact, region=6))[1] == "G5.0.0"


def test_a_case_no_rule_fits_is_an_error(nb):
    with pytest.raises(pc.UserError, match="no rule"):
        pl.decide(nb.rules[:3], dict(fare=5, days=100, flex=True, loyalty=0, channel=0, region=0, amount=0))


def test_the_last_rule_never_decides_and_overlaps_only_one_rule(nb):
    assert pl.last_rule_never_decides(nb) is True
    assert pl.last_rule_overlaps(nb) == [("G5.0.0", "deny")]


def test_the_python_outcome_equals_the_z3_priority_order_outcome_on_all_100(nb, cases):
    for c in cases:
        facts = {k: c[k] for k in pl.FACTS}
        assert pl.z3_outcome(nb, facts) == c["plain"], c["id"]


def test_a_plain_outcome_that_z3_disagrees_with_stops_the_build(nb, cases):
    wrong = [dict(cases[0], plain="deny" if cases[0]["plain"] != "deny" else "full")] + cases[1:]
    with pytest.raises(pc.UserError, match="case 0"):
        pl.verify_with_solver(nb, wrong)


# ---- the cases -------------------------------------------------------------------------------

def test_there_are_100_unique_cases_with_ids_in_order(cases):
    assert len(cases) == 100
    assert [c["id"] for c in cases] == list(range(100))
    assert len({tuple(c[k] for k in pl.FACTS) for c in cases}) == 100


def test_every_fact_is_inside_the_notebooks_bounds(nb, cases):
    for c in cases:
        assert isinstance(c["flex"], bool)
        for k, (lo, hi) in nb.ranges.items():
            assert lo <= c[k] <= hi, (c["id"], k, c[k])


def test_every_one_of_the_48_cell_rules_decides_at_least_one_case(cases, nb):
    deciders = {c["rule"] for c in cases}
    assert {r.rid for r in nb.rules[:48]} <= deciders
    assert "G49" not in deciders


def test_the_sources_are_48_rule_cells_24_band_edges_8_g49_and_20_uniform(cases):
    counts = {s: sum(c["source"] == s for c in cases) for s in {c["source"] for c in cases}}
    assert counts == {"rule-cell": 48, "band-edge": 24, "g49-exact": 1, "g49-near": 7, "uniform": 20}


def test_each_of_the_six_band_edge_days_has_four_edge_cases(cases):
    edge = [c for c in cases if c["source"] == "band-edge"]
    assert sorted({c["days"] for c in edge}) == [1, 2, 6, 7, 13, 14]
    assert all(sum(c["days"] == d for c in edge) == 4 for d in (1, 2, 6, 7, 13, 14))


def test_the_exact_g49_case_is_there_once_and_the_near_misses_each_change_one_fact(nb, cases):
    g49 = {k: v for k, op, v in nb.rules[48].triples}
    exact = [c for c in cases if c["source"] == "g49-exact"]
    assert len(exact) == 1 and {k: exact[0][k] for k in g49} == g49
    assert exact[0]["plain"] == "deny" and exact[0]["rule"] == "G5.0.0"
    near = [c for c in cases if c["source"] == "g49-near"]
    assert sorted(next(k for k in g49 if c[k] != g49[k]) for c in near) == sorted(g49)
    assert all(sum(c[k] != g49[k] for k in g49) == 1 for c in near)


def test_the_cases_are_shuffled_so_a_short_run_sees_several_sources(cases):
    assert len({c["source"] for c in cases[:20]}) >= 3


def test_the_case_sentence_uses_the_words_of_the_rules():
    facts = dict(fare=3, days=12, flex=True, loyalty=1, channel=2, region=7, amount=1340)
    assert pl.case_sentence(facts) == ("The case: fare class 3, 12 days before departure, flexible fare, loyalty tier 1, "
                                       "channel 2, region 7, claim of 1340.")
    assert "1 day before departure" in pl.case_sentence(dict(facts, days=1))
    assert "0 days before departure" in pl.case_sentence(dict(facts, days=0))


def test_the_case_sentence_refuses_a_fact_that_is_missing_or_not_a_whole_number():
    facts = dict(fare=3, days=12, flex=True, loyalty=1, channel=2, region=7, amount=1340)
    with pytest.raises(pc.UserError, match="amount"):
        pl.case_sentence({k: v for k, v in facts.items() if k != "amount"})
    with pytest.raises(pc.UserError, match="days"):
        pl.case_sentence(dict(facts, days=2.5))
    with pytest.raises(pc.UserError, match="flex"):
        pl.case_sentence(dict(facts, flex=1))


def test_the_case_set_is_the_same_every_time(nb, cases):
    assert pl.cases_bytes(pl.build_cases(nb)) == pl.cases_bytes(cases)


# ---- the prompt ------------------------------------------------------------------------------

def test_the_prompt_lists_the_49_rules_in_order_states_the_priority_and_asks_for_one_word(nb):
    template = pl.render_prompt_template(nb)
    lines = template.splitlines()
    rule_lines = [ln for ln in lines if ln.startswith("- G")]
    assert len(rule_lines) == 49
    assert [ln.split(":")[0][2:] for ln in rule_lines] == [r.rid for r in nb.rules]
    assert "first one listed decides" in lines[0]
    assert template.count("{case}") == 1
    assert template.rstrip().endswith(pc.INSTRUCTION)
    assert pc.LEGEND in template


def test_the_prompt_text_comes_only_from_the_rules_it_has_no_outcome_the_rule_does_not_give(nb):
    template = pl.render_prompt_template(nb)
    for r in nb.rules:
        assert pl.rule_line(r) in template


# ---- files and the command line --------------------------------------------------------------

def test_the_files_on_disk_match_a_rebuild():
    files = pl.build_all()
    assert pl.check_all(files, OUT) == []


def test_the_meta_file_records_the_hashes_the_run_checks_and_the_facts_about_the_policy():
    meta = json.loads((OUT / "long_cases.meta.json").read_text())
    assert meta["n_cases"] == 100 and meta["n_rules"] == 49
    assert meta["cases_sha256"] == pl.sha256_bytes((OUT / "long_cases.jsonl").read_bytes())
    assert meta["prompt_sha256"] == pl.sha256_bytes((OUT / "long_prompt.txt").read_bytes())
    assert meta["last_rule_never_decides"] is True
    assert meta["last_rule_overlaps"] == [["G5.0.0", "deny"]]
    assert meta["z3_agrees_on"] == 100
    assert sum(meta["plain_outcomes"].values()) == 100
    assert meta["sources"] == {"rule-cell": 48, "band-edge": 24, "g49-exact": 1, "g49-near": 7, "uniform": 20}


def test_the_cases_file_is_readable_by_the_runner():
    import policy_llm_run as pr
    template, rows = pr.read_cases(OUT / "long_cases.jsonl", OUT / "long_prompt.txt", OUT / "long_cases.meta.json")
    assert len(rows) == 100 and template.count("{case}") == 1
    assert pr.fill_prompt(template, rows[0]["case_text"]).count("The case:") == 1


def test_the_script_writes_three_files_and_check_passes_on_them(tmp_path):
    done = subprocess.run([sys.executable, str(SCRIPT), "--out", str(tmp_path)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert sorted(p.name for p in tmp_path.iterdir()) == ["long_cases.jsonl", "long_cases.meta.json", "long_prompt.txt"]
    assert (tmp_path / "long_cases.jsonl").read_bytes() == (OUT / "long_cases.jsonl").read_bytes()
    again = subprocess.run([sys.executable, str(SCRIPT), "--out", str(tmp_path), "--check"], capture_output=True, text=True)
    assert again.returncode == 0 and again.stdout.startswith("ok:")


def test_check_fails_with_a_one_line_error_when_a_file_was_edited(tmp_path):
    subprocess.run([sys.executable, str(SCRIPT), "--out", str(tmp_path)], capture_output=True, text=True, check=True)
    (tmp_path / "long_prompt.txt").write_text("changed\n")
    done = subprocess.run([sys.executable, str(SCRIPT), "--out", str(tmp_path), "--check"], capture_output=True, text=True)
    assert done.returncode == 1
    assert done.stderr.startswith("error: ") and "long_prompt.txt" in done.stderr and "Traceback" not in done.stderr


def test_a_notebook_without_the_long_policy_stops_the_script_and_writes_nothing(tmp_path):
    nb_path = tmp_path / "nb.ipynb"
    nb_path.write_text(json.dumps({"cells": [{"cell_type": "code", "source": ["x = 1"]}]}))
    out = tmp_path / "out"
    done = subprocess.run([sys.executable, str(SCRIPT), "--notebook", str(nb_path), "--out", str(out)], capture_output=True, text=True)
    assert done.returncode == 1
    assert done.stderr.startswith("error: ") and "Traceback" not in done.stderr
    assert not out.exists()


def test_a_missing_notebook_is_a_one_line_error(tmp_path):
    done = subprocess.run([sys.executable, str(SCRIPT), "--notebook", str(tmp_path / "none.ipynb"), "--out", str(tmp_path / "o")],
                          capture_output=True, text=True)
    assert done.returncode == 1 and done.stderr.startswith("error: cannot read notebook")


def test_the_notebook_file_is_not_written_by_the_script():
    path = ROOT / "07_policy_check.ipynb"
    before = path.read_bytes()
    pl.build_all()
    assert path.read_bytes() == before
