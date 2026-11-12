"""Tests for policy_llm_summary.py (task 4.1 of docs/policy_llm_plan.md).

The fixture is a small policy world written to a temporary folder: 12 five-rule cases, two Qwen models, three hosted
models (one skipped), and 6 cases of a longer policy. The counts are small enough to check by hand.
"""
import fcntl
import itertools
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
from scipy.stats import fisher_exact

import policy_llm_projection as proj
import policy_llm_run as pr
import policy_llm_summary as ps
from ncm_generate import UserError

TEMPLATE = "Rules.\nCase: {case}\nAnswer with one word: full, partial or deny.\n"
LONG_TEMPLATE = "Long rules.\nCase: {case}\nAnswer with one word: full, partial or deny.\n"

# (days, flex, airline, plain): ids 0 to 11. Threshold-day cases (days 1, 2, 13, 14, airline did not cancel): ids 1 to 4.
FIVE = [(50, False, False, "full"), (1, False, False, "deny"), (2, False, False, "partial"), (13, False, False, "partial"),
        (14, False, False, "full"), (0, False, False, "deny"), (1, False, True, "full"), (5, False, False, "partial"),
        (30, False, False, "full"), (20, False, False, "full"), (7, False, False, "partial"), (40, False, False, "full")]
LONG = [("rule-cell", "full"), ("rule-cell", "partial"), ("band-edge", "partial"), ("band-edge", "deny"),
        ("uniform", "deny"), ("g49-exact", "deny")]
LARGE_REPLIES = {1: "Deny. It is not full.", 5: "deny", 7: "Let me think about the rules first."}   # the rest: "full"


def jsonl(path: Path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def result_row(system, cid, reply, cases, template, **extra):
    plain = cases[cid]["plain"]
    parsed = pr.parse_outcome(reply)
    row = {"system": system, "model": system, "case_id": cid, "reply": reply, "parsed": parsed, "plain": plain,
           "correct": parsed == plain, "hit_token_limit": False, "seconds": 2.0 + cid,
           "prompt_sha256": pr.prompt_hash(pr.fill_prompt(template, cases[cid]["case_text"]))}
    row.update(extra)
    return row


def write_policy(folder: Path, cases_name, prompt_name, meta_name, cases, template, meta_extra=None):
    jsonl(folder / cases_name, cases)
    (folder / prompt_name).write_text(template, encoding="utf-8")
    meta = {"cases_sha256": pr.sha256_hex((folder / cases_name).read_bytes()),
            "prompt_sha256": pr.sha256_hex((folder / prompt_name).read_bytes())}
    meta.update(meta_extra or {})
    (folder / meta_name).write_text(json.dumps(meta), encoding="utf-8")


def build(folder: Path):
    """Write the whole fixture into `folder` and return (cases, long cases)."""
    cases = [{"id": i, "days": d, "flex": f, "airline": a, "plain": o, "source": "generator",
              "case_text": f"Case sentence {i}."} for i, (d, f, a, o) in enumerate(FIVE)]
    write_policy(folder, "cases.jsonl", "prompt.txt", "cases.meta.json", cases, TEMPLATE)
    rows = [result_row("qwen3-0.6b", i, "full", cases, TEMPLATE) for i in range(12)]
    rows += [result_row("qwen3-1.7b", i, LARGE_REPLIES.get(i, "full"), cases, TEMPLATE) for i in range(12)]
    # hosted: A answers cases 0 to 5 right; B answers 0 to 3 with two empty replies; C was skipped
    rows += [result_row("v/a:free", i, cases[i]["plain"], cases, TEMPLATE, provider="openrouter", max_tokens=1024) for i in range(6)]
    rows += [result_row("v/b:free", i, "" if i in (1, 2) else cases[i]["plain"], cases, TEMPLATE, provider="openrouter",
                        max_tokens=2048 if i == 2 else 1024) for i in range(4)]
    jsonl(folder / "policy_llm_results.jsonl", rows)
    hosted = {"date": "2026-11-11", "models": {
        "v/a:free": {"n": 6, "right": 6, "state": "ran", "reason": None},
        "v/b:free": {"n": 4, "right": 2, "state": "ran", "reason": None},
        "v/c:free": {"n": 0, "right": 0, "state": "skipped", "reason": "HTTP 403 not available in your region"}}}
    (folder / "policy_llm_hosted_models.json").write_text(json.dumps(hosted), encoding="utf-8")
    long_cases = [{"id": i, "fare": 1, "days": 3 + i, "plain": o, "source": src, "case_text": f"Long case {i}."}
                  for i, (src, o) in enumerate(LONG)]
    write_policy(folder, "long_cases.jsonl", "long_prompt.txt", "long_cases.meta.json", long_cases, LONG_TEMPLATE,
                 {"n_rules": 49, "last_rule": "G49", "last_rule_never_decides": True})
    long_replies = ["full", "full", "partial", "To determine the refund, we need to check the rules", "full", "full"]
    lrows = [result_row("qwen3-1.7b", i, r, long_cases, LONG_TEMPLATE, hit_token_limit=pr.parse_outcome(r) is None)
             for i, r in enumerate(long_replies)]
    jsonl(folder / "long_policy_results.jsonl", lrows)
    return cases, long_cases


@pytest.fixture
def folder(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    build(d)
    return d


@pytest.fixture
def data(folder):
    return ps.load(folder, cases_run=12)


def edit_rows(path: Path, fn):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    fn(rows)
    jsonl(path, rows)


# ---- Fisher exact -------------------------------------------------------------------------------

def test_fisher_matches_scipy_on_every_small_table():
    for a, b, c, d in itertools.product(range(5), repeat=4):
        assert ps.fisher_exact_two_sided(a, b, c, d) == pytest.approx(fisher_exact([[a, b], [c, d]])[1], rel=1e-9, abs=1e-12), (a, b, c, d)


@pytest.mark.parametrize("table", [(25, 20, 11, 94), (25, 20, 9, 96), (2, 2, 2, 6), (40, 3, 5, 52), (0, 30, 12, 8)])
def test_fisher_matches_scipy_on_tables_of_the_size_used_here(table):
    a, b, c, d = table
    assert ps.fisher_exact_two_sided(a, b, c, d) == pytest.approx(fisher_exact([[a, b], [c, d]])[1], rel=1e-9)


def test_fisher_known_value_of_the_tea_tasting_table():
    assert ps.fisher_exact_two_sided(3, 1, 1, 3) == pytest.approx(0.4857142857, abs=1e-9)


def test_fisher_counts_tables_exactly_as_likely_as_the_observed_one():
    # margins 2/2/2: the tables [[0,2],[2,0]] and [[2,0],[0,2]] have the same probability, so both are in the sum
    assert ps.fisher_exact_two_sided(0, 2, 2, 0) == pytest.approx(2 / 6)


def test_fisher_is_one_when_nothing_can_differ():
    assert ps.fisher_exact_two_sided(1, 1, 1, 1) == 1.0
    assert ps.fisher_exact_two_sided(0, 0, 3, 4) == 1.0
    assert ps.fisher_exact_two_sided(0, 5, 0, 7) == 1.0


def test_fisher_refuses_a_negative_count():
    with pytest.raises(ValueError, match="negative"):
        ps.fisher_exact_two_sided(-1, 2, 3, 4)


# ---- the three decision rules ---------------------------------------------------------------------

def test_p1_holds_only_when_the_upper_end_is_below_95_percent():
    assert ps.decide_p1(116, 150)                      # upper end 83.3%
    assert not ps.decide_p1(150, 150)                  # upper end 100%
    lo, hi = ps.wilson_interval(140, 150)
    assert hi > 0.95 and not ps.decide_p1(140, 150)    # 93.3% accuracy, upper end 96.6%: not below 95%
    assert ps.decide_p1(130, 150)                      # 86.7% accuracy, upper end 90.7%


def test_p2_needs_p_below_alpha_and_the_larger_model_ahead():
    assert ps.decide_p2(ps.Paired(10, 0, 6, 4))                    # 6 vs 0: p = 0.03125
    assert not ps.decide_p2(ps.Paired(10, 0, 5, 4))                # 5 vs 0: p = 0.0625, the boundary falls the other way
    assert not ps.decide_p2(ps.Paired(10, 6, 0, 4))                # significant, but the smaller model is the better one
    assert not ps.decide_p2(ps.Paired(114, 0, 2, 34))              # the real run: 2 vs 0, p = 0.5


def test_p3_needs_p_below_alpha_and_the_higher_rate_on_threshold_days():
    assert ps.decide_p3(ps.Cluster(25, 45, 11, 105, ps.fisher_exact_two_sided(25, 20, 11, 94)))
    low = ps.Cluster(0, 20, 20, 20, ps.fisher_exact_two_sided(0, 20, 20, 0))
    assert low.p < 0.05 and not low.higher_at_thresholds and not ps.decide_p3(low)
    assert not ps.decide_p3(ps.Cluster(3, 10, 2, 10, ps.fisher_exact_two_sided(3, 7, 2, 8)))     # higher, not significant


# ---- small helpers -------------------------------------------------------------------------------

@pytest.mark.parametrize("days,airline,want", [(1, False, True), (2, False, True), (13, False, True), (14, False, True),
                                                (1, True, False), (0, False, False), (3, False, False), (15, False, False)])
def test_a_threshold_day_case_is_days_1_2_13_14_with_no_airline_cancellation(days, airline, want):
    assert ps.is_adjacent({"days": days, "airline": airline}) is want


def test_error_kind_names_the_four_kinds(data):
    cases = data.five.cases
    right = {"correct": True, "parsed": "full"}
    assert ps.error_kind(right, cases[0]) == "right"
    assert ps.error_kind({"correct": False, "parsed": "full"}, cases[2]) == "wrong outcome on a threshold day"
    assert ps.error_kind({"correct": False, "parsed": "full"}, cases[10]) == "wrong outcome on another day"
    assert ps.error_kind({"correct": False, "parsed": None}, cases[2]) == "no outcome"
    assert ps.error_kind({"correct": False, "parsed": None}, cases[10]) == "no outcome"


def test_formats():
    assert ps.fmt_p(0.5) == "0.500" and ps.fmt_p(0.0000143) == "1.43e-05" and ps.fmt_p(0.001) == "0.001"
    assert ps.share(114, 150) == "114 of 150 (76.0%)" and ps.share(0, 0) == "0 of 0"
    assert ps.ids_label([0, 1, 2, 3]) == "0 to 3"
    assert ps.ids_label([0, 1, 3, 4]) == "0 to 4 (1 missing: 2)"
    assert ps.ids_label(list(range(0, 20, 2))) == "0 to 18 (9 missing: 1, 3, 5, 7, 9, ...)"


# ---- reading and refusing ----------------------------------------------------------------------

def test_load_reads_the_fixture(data):
    assert data.cases_run == 12 and set(data.qwen) == {"qwen3-0.6b", "qwen3-1.7b"}
    assert sorted(data.hosted) == ["v/a:free", "v/b:free"] and len(data.long_rows) == 6


def test_load_refuses_a_cases_run_outside_the_file(folder):
    for bad in (0, 13, -1):
        with pytest.raises(UserError, match="--cases-run"):
            ps.load(folder, cases_run=bad)


def test_load_refuses_a_cases_file_that_no_longer_matches_its_hash(folder):
    (folder / "cases.jsonl").write_text((folder / "cases.jsonl").read_text().replace('"deny"', '"full"', 1))
    with pytest.raises(UserError, match="SHA-256"):
        ps.load(folder, cases_run=12)


def test_load_refuses_a_prompt_that_no_longer_matches_its_hash(folder):
    (folder / "long_prompt.txt").write_text(LONG_TEMPLATE.replace("one word", "two words"))
    with pytest.raises(UserError, match="long_prompt.txt differs"):
        ps.load(folder, cases_run=12)


def test_load_refuses_cases_without_the_facts_a_policy_needs(folder):
    cases = [json.loads(line) for line in (folder / "cases.jsonl").read_text().splitlines()]
    del cases[3]["airline"]
    write_policy(folder, "cases.jsonl", "prompt.txt", "cases.meta.json", cases, TEMPLATE)
    with pytest.raises(UserError, match="cases.jsonl line 4"):
        ps.load(folder, cases_run=12)


@pytest.mark.parametrize("change,match", [
    (lambda r: r[0].update(plain="deny"), "results.jsonl line 1: plain outcome"),
    (lambda r: r[0].update(parsed="deny"), "line 1: parsed"),
    (lambda r: r[0].update(reply="partial"), "line 1: parsed"),
    (lambda r: r[0].update(correct=False), "line 1: correct is False"),
    (lambda r: r[0].update(prompt_sha256="0" * 16), "line 1: prompt hash"),
    (lambda r: r[0].update(case_id=99), "line 1: case_id 99"),
    (lambda r: r[0].update(case_id=True), "line 1: case_id True"),
    (lambda r: r[0].update(seconds=0), "line 1: seconds"),
    (lambda r: r[0].update(seconds=True), "line 1: seconds"),
    (lambda r: r[0].pop("hit_token_limit"), "line 1: hit_token_limit"),
    (lambda r: r[0].update(reply=None), "line 1: reply is not text"),
    (lambda r: r[0].update(system="gpt-x"), "line 1: unknown system 'gpt-x'"),
    (lambda r: r[0].update(provider="elsewhere"), "line 1: provider 'elsewhere'"),
    (lambda r: r.append(dict(r[0])), "appears twice"),
])
def test_a_row_that_disagrees_with_the_cases_or_itself_stops_the_script_with_its_line(folder, change, match):
    edit_rows(folder / "policy_llm_results.jsonl", change)
    with pytest.raises(UserError, match=match):
        ps.load(folder, cases_run=12)


def test_a_line_that_is_not_json_is_named(folder):
    path = folder / "policy_llm_results.jsonl"
    path.write_text(path.read_text() + "{not json\n")
    with pytest.raises(UserError, match="line 35 is not JSON"):
        ps.load(folder, cases_run=12)


def test_a_missing_case_for_a_qwen_model_is_refused_and_named(folder):
    edit_rows(folder / "policy_llm_results.jsonl", lambda r: r.pop(15))        # qwen3-1.7b case 3
    with pytest.raises(UserError, match=r"qwen3-1.7b must have case ids 0 to 11 once each; missing \[3\]"):
        ps.load(folder, cases_run=12)


def test_rows_beyond_the_cases_run_are_refused_so_none_are_dropped_silently(folder):
    with pytest.raises(UserError, match=r"qwen3-0.6b must have case ids 0 to 9 once each; extra \[10, 11\]"):
        ps.load(folder, cases_run=10)


def test_hosted_rows_beyond_the_cases_run_are_refused(folder):
    """Only the hosted guard may fire here: the Qwen rows are cut to ids 0 to 9, which is what --cases-run 10 asks for."""
    path = folder / "policy_llm_results.jsonl"
    cases = [json.loads(line) for line in (folder / "cases.jsonl").read_text().splitlines()]
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows = [r for r in rows if "provider" in r or r["case_id"] < 10]
    rows.append(result_row("v/b:free", 11, cases[11]["plain"], cases, TEMPLATE, provider="openrouter", max_tokens=1024))
    jsonl(path, rows)
    status = folder / "policy_llm_hosted_models.json"
    doc = json.loads(status.read_text())
    doc["models"]["v/b:free"].update(n=5, right=3)
    status.write_text(json.dumps(doc))
    with pytest.raises(UserError, match=r"v/b:free has rows for case ids \[11\], beyond the 10 analysed"):
        ps.load(folder, cases_run=10)


def test_the_hosted_status_file_must_agree_with_the_hosted_rows(folder):
    path = folder / "policy_llm_hosted_models.json"
    doc = json.loads(path.read_text())
    doc["models"]["v/b:free"]["right"] = 4
    path.write_text(json.dumps(doc))
    with pytest.raises(UserError, match="disagrees with the rows of v/b:free"):
        ps.load(folder, cases_run=12)


def test_a_hosted_model_missing_from_the_status_file_is_refused(folder):
    path = folder / "policy_llm_hosted_models.json"
    doc = json.loads(path.read_text())
    del doc["models"]["v/a:free"]
    path.write_text(json.dumps(doc))
    with pytest.raises(UserError, match="v/a:free"):
        ps.load(folder, cases_run=12)


def test_a_missing_or_damaged_status_file_is_a_clean_error(folder):
    (folder / "policy_llm_hosted_models.json").write_text("{")
    with pytest.raises(UserError, match="is not JSON"):
        ps.load(folder, cases_run=12)
    (folder / "policy_llm_hosted_models.json").unlink()
    with pytest.raises(UserError, match="hosted status file not found"):
        ps.load(folder, cases_run=12)


def test_the_long_policy_rows_must_hold_every_long_case_once(folder):
    edit_rows(folder / "long_policy_results.jsonl", lambda r: r.pop())
    with pytest.raises(UserError, match=r"qwen3-1.7b must have case ids 0 to 5 once each; missing \[5\]"):
        ps.load(folder, cases_run=12)


def test_a_hosted_row_in_the_long_policy_file_is_refused(folder):
    edit_rows(folder / "long_policy_results.jsonl", lambda r: r[0].update(provider="openrouter"))
    with pytest.raises(UserError, match="provider 'openrouter' is not expected"):
        ps.load(folder, cases_run=12)


# ---- the numbers on the fixture ----------------------------------------------------------------------

def test_paired_counts_on_the_fixture(data):
    pr_ = ps.paired(data.qwen["qwen3-0.6b"], data.qwen["qwen3-1.7b"])
    assert pr_ == ps.Paired(both=6, only_small=0, only_large=2, neither=4) and pr_.discordant == 2


def test_kind_counts_split_the_large_models_errors_into_three_kinds(data):
    counts = ps.kind_counts(data.qwen["qwen3-1.7b"], data.five.cases)
    # wrong: cases 2 and 3 on a threshold day; case 10 on another day; case 7 has no outcome word
    assert dict(counts) == {"right": 8, "wrong outcome on a threshold day": 2, "wrong outcome on another day": 1, "no outcome": 1}


def test_cluster_counts_and_p_on_the_fixture(data):
    c = ps.cluster(data.qwen["qwen3-1.7b"], data.five.cases)
    assert (c.adj_wrong, c.adj_n, c.other_wrong, c.other_n) == (2, 4, 2, 8)
    assert c.p == pytest.approx(fisher_exact([[2, 2], [2, 6]])[1]) and c.higher_at_thresholds


def test_cluster_among_cases_that_do_not_require_full(data):
    cases = data.five.cases
    c = ps.cluster(data.qwen["qwen3-1.7b"], cases, not_full_only=True)
    # cases that need a non-full word: threshold days 1, 2, 3 (ids 1, 2, 3); other days 5, 7, 10 (ids 5, 7, 10)
    assert (c.adj_wrong, c.adj_n, c.other_wrong, c.other_n) == (2, 3, 2, 3)


def test_cluster_refuses_an_empty_group(data):
    only_far = {i: r for i, r in data.qwen["qwen3-1.7b"].items() if i in (0, 5, 7)}
    with pytest.raises(UserError, match="one of the two groups is empty"):
        ps.cluster(only_far, data.five.cases)


def test_baseline_rows_are_the_plain_function_or_one_word(data):
    cases = data.five.cases
    assert ps.right_of(ps.baseline_rows(cases, None)) == 12
    assert ps.right_of(ps.baseline_rows(cases, "full")) == 6
    assert ps.right_of(ps.baseline_rows(cases, "partial")) == 4


# ---- the blocks ---------------------------------------------------------------------------------

def test_the_five_rule_block_states_the_counts_of_the_fixture(data):
    text = ps.render_five(data)
    assert text.splitlines()[0] == ps.begin_marker("five-rule policy") and text.splitlines()[-1] == ps.end_marker("five-rule policy")
    assert "| Plain function (by construction) | 12 | 12 | 100.0% |" in text
    assert "| Always `full` (not a model) | 12 | 6 | 50.0% |" in text
    assert "| Qwen3-0.6B | 12 | 6 | 50.0% |" in text and "| Qwen3-1.7B | 12 | 8 | 66.7% |" in text
    assert "both right 6, only Qwen3-1.7B right 2, only Qwen3-0.6B right 0, both wrong 4 (2 discordant pairs)" in text
    assert "| Qwen3-1.7B | 8 | 2 | 1 | 1 | 12 |" in text
    assert "| Qwen3-0.6B | 6 | 3 | 3 | 0 | 12 |" in text


def test_the_five_rule_block_prints_each_decision_with_its_numbers(data):
    text = ps.render_five(data)
    lo, hi = ps.wilson_interval(8, 12)
    assert f"`P1 SUPPORTED: Qwen3-1.7B agrees with the plain function on 8 of 12 (66.7%), Wilson 95% interval {100 * lo:.1f} to {100 * hi:.1f}" in text
    assert "`P2 NOT SUPPORTED: Qwen3-1.7B is right on 8 cases and Qwen3-0.6B on 6; exact two-sided McNemar p = 0.500 on 2 discordant pairs (2 right only for Qwen3-1.7B, 0 only for Qwen3-0.6B)" in text
    assert "the smallest p that any split could give is 0.500" in text
    assert "`P3 NOT SUPPORTED for Qwen3-1.7B: error rate 2 of 4 (50.0%) on cases within one day of a threshold against 2 of 8 (25.0%) elsewhere" in text
    assert "`P3 NOT SUPPORTED for Qwen3-0.6B: error rate 3 of 4 (75.0%)" in text
    assert "the always-`full` rule is right on 6" in text


def test_the_five_rule_block_says_a_failed_hypothesis_failed(data):
    text = ps.render_five(data)
    assert "NOT SUPPORTED" in text
    assert text.count("NOT SUPPORTED") == 3 and "SUPPORTED:" in text


def test_p1_fails_in_the_block_when_the_large_model_is_right_on_every_case(folder):
    edit_rows(folder / "policy_llm_results.jsonl", lambda r: [x.update(reply=x["plain"], parsed=x["plain"], correct=True)
                                                              for x in r if x["system"] == "qwen3-1.7b"])
    text = ps.render_five(ps.load(folder, cases_run=12))
    assert "`P1 NOT SUPPORTED: Qwen3-1.7B agrees with the plain function on 12 of 12 (100.0%)" in text


# ---- task 4.1b: replies per outcome word, and accuracy where `full` is not required -----------------------

def cut_to_first_ten(folder):
    """The fixture with the Qwen rows cut to case ids 0 to 9, so that --cases-run 10 is a true subset of the 12 cases."""
    edit_rows(folder / "policy_llm_results.jsonl", lambda r: r.__setitem__(slice(None), [x for x in r if "provider" in x or x["case_id"] < 10]))
    return ps.load(folder, cases_run=10)


def test_the_block_gives_the_share_of_replies_per_outcome_word_for_each_model(data):
    text = ps.render_five(data)
    assert "| System | n | `full` | `partial` | `deny` | No outcome word |" in text
    # required by the plain function on the 12 cases: full 6, partial 4, deny 2
    assert "| Plain function (by construction) | 12 | 6 (50.0%) | 4 (33.3%) | 2 (16.7%) | 0 (0.0%) |" in text
    assert "| Always `full` (not a model) | 12 | 12 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |" in text
    assert "| Qwen3-0.6B | 12 | 12 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |" in text
    # the larger model: ids 1 and 5 say deny, id 7 gives no outcome word, the other nine say full
    assert "| Qwen3-1.7B | 12 | 9 (75.0%) | 0 (0.0%) | 2 (16.7%) | 1 (8.3%) |" in text


def test_the_block_gives_accuracy_where_full_is_not_required_with_a_wilson_interval(data):
    text = ps.render_five(data)
    lo, hi = ps.wilson_interval(2, 6)
    lo0, hi0 = ps.wilson_interval(0, 6)
    assert ("| System | Right where `full` is required (6 cases) | Right where `full` is not required (6 cases) | Accuracy there "
            "| Wilson 95% there | Right where `partial` is required (4 cases) | Right where `deny` is required (2 cases) |") in text
    assert f"| Qwen3-1.7B | 6 of 6 | 2 of 6 | 33.3% | {100 * lo:.1f} to {100 * hi:.1f} | 0 of 4 | 2 of 2 |" in text
    assert f"| Qwen3-0.6B | 6 of 6 | 0 of 6 | 0.0% | {100 * lo0:.1f} to {100 * hi0:.1f} | 0 of 4 | 0 of 2 |" in text
    assert f"| Always `full` (not a model) | 6 of 6 | 0 of 6 | 0.0% | {100 * lo0:.1f} to {100 * hi0:.1f} | 0 of 4 | 0 of 2 |" in text
    assert "| Plain function (by construction) | 6 of 6 | 6 of 6 | 100.0% |" in text


def test_the_two_new_tables_come_before_the_decisions_and_inside_the_markers(data):
    lines = ps.render_five(data).splitlines()
    heading = next(i for i, ln in enumerate(lines) if ln.startswith("### Replies by outcome word"))
    assert 0 < heading < next(i for i, ln in enumerate(lines) if ln.startswith("### Decisions"))
    assert "not pre-registered" in lines[heading]


def test_the_baseline_over_all_cases_of_the_file_is_not_mistaken_for_the_baseline_of_the_cases_run(folder):
    sub = cut_to_first_ten(folder)
    text = ps.render_five(sub)
    # ids 0 to 9 hold 5 `full` cases; all 12 cases hold 6; the plan names both figures and says which one is the baseline
    assert "right on 5 of 10 (50.0%): the baseline each model is read against" in text
    assert "Over all 12 cases of the file it is 6 of 12 (50.0%), but only the first 10 were run, so that is not the baseline" in text


def test_the_all_cases_sentence_is_left_out_when_every_case_of_the_file_was_run(data):
    assert "Over all" not in ps.render_five(data)


def test_every_decision_line_is_read_against_the_always_full_baseline(data):
    lines = [ln for ln in ps.render_five(data).splitlines() if ln.startswith("`P")]
    assert len(lines) == 4                                          # P1, P2 and P3 for each of the two models
    assert all("Read against the baseline" in ln for ln in lines)


def test_p3_lines_say_how_the_model_differs_from_answering_full(data):
    text = ps.render_five(data)
    # answering full is wrong on 3 of the 4 threshold-day cases (ids 1, 2, 3) and on 3 of the 8 others (ids 5, 7, 10); the 0.6B
    # answers full everywhere, so it matches; the 1.7B is wrong on 2 of 4 (id 1 is right) and on 2 of 8 (id 5 is right)
    small = next(ln for ln in text.splitlines() if ln.startswith("`P3") and "for Qwen3-0.6B" in ln)
    large = next(ln for ln in text.splitlines() if ln.startswith("`P3") and "for Qwen3-1.7B" in ln)
    assert "answering `full` on every case gives 3 of 4 (75.0%) on threshold-day cases against 3 of 8 (37.5%) elsewhere" in small
    assert "this model makes the same number of errors as that rule on threshold-day cases and the same number of errors as that rule elsewhere" in small
    assert "this model makes 1 fewer error than that rule on threshold-day cases and 1 fewer error than that rule elsewhere" in large


def test_the_p1_line_reports_the_cases_that_do_not_require_full(data):
    p1 = next(ln for ln in ps.render_five(data).splitlines() if ln.startswith("`P1"))
    lo, hi = ps.wilson_interval(2, 6)
    assert f"On the 6 cases that do not require `full` it is right on 2 of 6 (33.3%), Wilson 95% {100 * lo:.1f} to {100 * hi:.1f}" in p1


def test_reply_counts_count_a_reply_with_no_outcome_word_as_its_own_kind(data):
    counts = ps.reply_counts(data.qwen["qwen3-1.7b"])
    assert dict(counts) == {"full": 9, "deny": 2, "no outcome": 1}


def test_reply_counts_refuse_a_parsed_word_that_is_not_an_outcome():
    with pytest.raises(UserError, match="not full, partial, deny or none"):
        ps.reply_counts({0: {"parsed": "refund", "correct": False}})


def test_right_where_counts_among_the_cases_that_need_the_given_words(data):
    cases = data.five.cases
    large = data.qwen["qwen3-1.7b"]
    assert ps.right_where(large, cases, ("partial", "deny")) == (2, 6)
    assert ps.right_where(large, cases, ("full",)) == (6, 6)
    assert ps.right_where(large, cases, ("deny",)) == (2, 2)


def test_a_case_set_with_no_case_that_needs_a_non_full_word_gets_no_interval_and_no_crash():
    cases = [{"id": i, "plain": "full", "days": 30, "airline": False} for i in range(3)]
    rows = ps.baseline_rows(cases, "full")
    cells = ps.not_full_cells(rows, cases)
    assert cells[1:4] == ["0 of 0", "no such case", "no such case"]


# ---- task 4.2: the wrong replies selected for an AI to read ------------------------------------------------

def synthetic(texts, plain="partial", days=2):
    """Cases whose sentences are `texts` and rows that are all wrong (the model said `full`), for the selection rule."""
    cases = [{"id": i, "plain": plain, "days": days, "airline": False, "case_text": t} for i, t in enumerate(texts)]
    rows = {i: {"parsed": "full", "correct": False, "reply": "full"} for i in range(len(texts))}
    return rows, cases


def test_twenty_wrong_replies_per_model_are_read_as_the_plan_says():
    assert ps.READ_PER_MODEL == 20


def test_the_selection_visits_every_group_of_wrong_replies_before_taking_a_second_from_any(data):
    cases, rows = data.five.cases, data.qwen["qwen3-0.6b"]
    # wrong: partial on a threshold day {2, 3}, partial on another day {7, 10}, deny on a threshold day {1}, deny on another day {5}
    assert ps.pick_for_reading(rows, cases, 4) == [1, 2, 5, 7]
    assert ps.pick_for_reading(rows, cases, 5) == [1, 2, 3, 5, 7]
    assert ps.pick_for_reading(rows, cases, 6) == [1, 2, 3, 5, 7, 10]


def test_the_selection_returns_every_wrong_reply_when_there_are_fewer_than_asked(data):
    cases = data.five.cases
    assert ps.pick_for_reading(data.qwen["qwen3-0.6b"], cases, 20) == [1, 2, 3, 5, 7, 10]
    assert ps.pick_for_reading(data.qwen["qwen3-1.7b"], cases, 20) == [2, 3, 7, 10]


def test_a_reply_with_no_outcome_word_is_a_group_of_its_own(data):
    # the 1.7B is wrong on 2 and 3 (threshold days), 7 (no outcome word) and 10 (another day): three groups
    assert ps.pick_for_reading(data.qwen["qwen3-1.7b"], data.five.cases, 3) == [2, 7, 10]


def test_the_selection_takes_one_case_of_each_sentence_before_repeating_a_sentence():
    rows, cases = synthetic(["a", "a", "b", "a", "c"])
    assert ps.pick_for_reading(rows, cases, 3) == [0, 2, 4]
    assert ps.pick_for_reading(rows, cases, 4) == [0, 1, 2, 4]


def test_the_selection_skips_right_answers_and_gives_nothing_when_nothing_is_wrong():
    rows, cases = synthetic(["a", "b", "c"])
    rows[1].update(parsed="partial", correct=True)
    assert ps.pick_for_reading(rows, cases, 5) == [0, 2]
    assert ps.pick_for_reading({i: {**r, "correct": True} for i, r in rows.items()}, cases, 5) == []


def test_the_selection_is_the_same_every_time_and_refuses_a_count_below_one(data):
    cases, rows = data.five.cases, data.qwen["qwen3-0.6b"]
    assert ps.pick_for_reading(rows, cases, 4) == ps.pick_for_reading(dict(reversed(list(rows.items()))), cases, 4)
    with pytest.raises(ValueError, match="at least one"):
        ps.pick_for_reading(rows, cases, 0)


def test_a_reply_is_shown_in_a_code_span_that_survives_a_table_cell():
    assert ps.code_span("full") == "`full`"
    assert ps.code_span("full\n\nExplanation: x") == "`full\\n\\nExplanation: x`"        # newlines shown as \n, on one line
    assert ps.code_span("a | b") == "`a \\| b`"
    assert ps.code_span("use `x`") == "`` use `x` ``"
    assert ps.code_span("``") == "``` `` ```"
    assert ps.reply_cell("") == "(empty reply)" and ps.reply_cell("deny") == "`deny`"


def test_the_five_rule_block_says_how_many_wrong_replies_were_selected_of_how_many(data):
    text = ps.render_five(data)
    assert "### Wrong replies selected for an AI to read (task 4.2)" in text
    assert "* Qwen3-0.6B: 6 of 6 wrong replies selected for reading." in text
    assert "* Qwen3-1.7B: 4 of 4 wrong replies selected for reading." in text
    assert ("In all 6: 6 are a single word, 0 have more words (0 cut at the token limit); the word given: `full` 6; "
            "they come from 6 different case sentences") in text
    assert ("In all 4: 3 are a single word, 1 has more words (0 cut at the token limit); the word given: `full` 3, "
            "no outcome word 1; they come from 4 different case sentences") in text


def test_words_given_lists_the_outcome_words_in_the_plans_order_and_leaves_out_the_unused(data):
    rows = {0: {"parsed": "deny"}, 1: {"parsed": "full"}, 2: {"parsed": None}, 3: {"parsed": "full"}, 4: {"parsed": None}}
    assert ps.words_given(rows, [0, 1, 2, 3, 4]) == "`full` 2, `deny` 1, no outcome word 2"
    assert ps.words_given(rows, [0]) == "`deny` 1"
    assert ps.words_given(rows, []) == ""


def test_the_block_tells_how_the_replies_were_picked_and_that_the_pick_is_not_a_random_sample(data):
    text = ps.render_five(data)
    assert "not a random sample" in text and "one reply per visit" in text


def test_the_block_counts_the_wrong_and_the_selected_replies_per_group(data):
    text = ps.render_five(data)
    assert ("| Required | Where the error falls | Qwen3-0.6B wrong | Qwen3-0.6B selected | Qwen3-1.7B wrong | Qwen3-1.7B selected |"
            in text)
    assert "| `partial` | wrong outcome on a threshold day | 2 | 2 | 2 | 2 |" in text
    assert "| `partial` | wrong outcome on another day | 2 | 2 | 1 | 1 |" in text
    assert "| `partial` | no outcome | 0 | 0 | 1 | 1 |" in text
    assert "| `deny` | wrong outcome on a threshold day | 1 | 1 | 0 | 0 |" in text
    assert "| `deny` | wrong outcome on another day | 1 | 1 | 0 | 0 |" in text
    assert "| All | every kind | 6 | 6 | 4 | 4 |" in text


def test_the_block_shows_each_selected_reply_verbatim_with_its_case(data):
    text = ps.render_five(data)
    assert "| Case | Required | Where the error falls | Case sentence | Reply | Cut at the token limit |" in text
    assert "| 7 | `partial` | wrong outcome on another day | Case sentence 7. | `full` | no |" in text
    assert "| 7 | `partial` | no outcome | Case sentence 7. | `Let me think about the rules first.` | no |" in text


def test_a_cut_reply_is_marked_cut_and_counted(folder):
    edit_rows(folder / "policy_llm_results.jsonl", lambda r: r[12 + 2].update(reply="full\n\nBecause R5 applies", hit_token_limit=True))
    text = ps.render_five(ps.load(folder, cases_run=12))
    assert "| 2 | `partial` | wrong outcome on a threshold day | Case sentence 2. | `full\\n\\nBecause R5 applies` | yes |" in text
    assert "In all 4: 2 are a single word, 2 have more words (1 cut at the token limit)" in text


def test_when_fewer_are_selected_than_are_wrong_the_tables_count_both_and_show_only_the_selected(data):
    text = "\n".join(ps.reading_lines(data, 2))
    assert "* Qwen3-0.6B: 2 of 6 wrong replies selected for reading." in text
    assert "* Qwen3-1.7B: 2 of 4 wrong replies selected for reading." in text
    assert "until 2 are picked or none is left" in text
    # groups in turn: partial on a threshold day, partial on another day, partial with no outcome word, then deny
    assert "| `partial` | wrong outcome on a threshold day | 2 | 1 | 2 | 1 |" in text
    assert "| `partial` | wrong outcome on another day | 2 | 1 | 1 | 1 |" in text
    assert "| `partial` | no outcome | 0 | 0 | 1 | 0 |" in text
    assert "| `deny` | wrong outcome on a threshold day | 1 | 0 | 0 | 0 |" in text
    assert "| All | every kind | 6 | 2 | 4 | 2 |" in text
    small = text.split("#### Qwen3-0.6B")[1].split("#### Qwen3-1.7B")[0]
    large = text.split("#### Qwen3-1.7B")[1]
    assert [ln.split(" | ")[0] for ln in small.splitlines() if ln.startswith("| ") and ln[2].isdigit()] == ["| 2", "| 7"]
    assert [ln.split(" | ")[0] for ln in large.splitlines() if ln.startswith("| ") and ln[2].isdigit()] == ["| 2", "| 10"]


def test_the_groups_are_visited_partial_before_deny_and_a_threshold_day_before_another_day(data):
    cases, rows = data.five.cases, data.qwen["qwen3-0.6b"]
    assert ps.pick_for_reading(rows, cases, 2) == [2, 7]
    assert ps.pick_for_reading(rows, cases, 3) == [1, 2, 7]


def test_a_model_with_no_wrong_reply_gets_a_plain_sentence_and_no_empty_table(folder):
    def all_right(rows):
        for r in rows[12:24]:                                     # the 1.7B's twelve rows
            r.update(reply=r["plain"], parsed=r["plain"], correct=True)
    edit_rows(folder / "policy_llm_results.jsonl", all_right)
    text = ps.render_five(ps.load(folder, cases_run=12))
    assert "* Qwen3-1.7B: 0 of 0 wrong replies selected for reading. In all 0: 0 are a single word, 0 have more words" in text
    assert "the word given: none; they come from 0 different case sentences" in text
    assert "#### Qwen3-1.7B: 0 wrong replies selected, in case-id order\n\nNo wrong reply to read.\n" in text
    assert "| All | every kind | 6 | 6 | 0 | 0 |" in text
    assert "#### Qwen3-0.6B: 6 wrong replies selected, in case-id order\n\n| Case |" in text           # the other model is unchanged


def test_the_reading_tables_come_last_in_the_block(data):
    lines = ps.render_five(data).splitlines()
    heading = next(i for i, ln in enumerate(lines) if ln.startswith("### Wrong replies selected"))
    assert heading > next(i for i, ln in enumerate(lines) if ln.startswith("Not pre-registered: the same counts"))
    assert lines[-1] == ps.end_marker("five-rule policy")


def test_the_committed_results_file_says_how_many_wrong_replies_were_read_and_by_whom():
    text = ps.DEFAULT_OUT.read_text(encoding="utf-8")
    assert "* Qwen3-0.6B: 20 of 36 wrong replies selected for reading." in text
    assert "* Qwen3-1.7B: 20 of 34 wrong replies selected for reading." in text
    assert "### Wrong replies read by an AI (task 4.2, written by hand)" in text


def test_the_hosted_block_gives_each_model_its_own_n_and_does_not_pool(data):
    text = ps.render_hosted(data)
    rows = [ln for ln in text.splitlines() if ln.startswith("| `")]
    assert len(rows) == 2
    a, b = rows
    assert a.startswith("| `v/a:free` | 6 | 6 | 100.0% |") and "| 0 to 5 |" in a
    assert b.startswith("| `v/b:free` | 4 | 2 | 50.0% |")
    assert "not pooled with the Qwen rows and not with each other" in text
    assert "10 rows for 2 models" in text


def test_the_hosted_block_counts_empty_replies_apart_as_the_services_answer(data):
    text = ps.render_hosted(data)
    b = next(ln for ln in text.splitlines() if ln.startswith("| `v/b:free`"))
    assert "| 2 (2 empty) |" in b
    a = next(ln for ln in text.splitlines() if ln.startswith("| `v/a:free`"))
    assert "| 0 |" in a and "empty" not in a
    assert "an empty reply is the service's answer" in text


def test_the_hosted_block_puts_the_qwen_models_on_the_same_case_ids(data):
    text = ps.render_hosted(data)
    a = next(ln for ln in text.splitlines() if ln.startswith("| `v/a:free`"))
    b = next(ln for ln in text.splitlines() if ln.startswith("| `v/b:free`"))
    # ids 0 to 5 hold full, deny, partial, partial, full, deny: always-full and Qwen3-0.6B are right on 2 (ids 0 and 4);
    # Qwen3-1.7B on 4 (also ids 1 and 5); model A is right on the 4 that do not require full
    assert a.endswith("| 4 of 4 (100.0%) | 2 of 6 | 4 of 6 | 2 of 6 |")
    # ids 0 to 3 hold full, deny, partial, partial: 1 right for 0.6B and always-full, 2 for 1.7B; B is right on 0 and 3 only
    assert b.endswith("| 1 of 3 (33.3%) | 1 of 4 | 2 of 4 | 1 of 4 |")


def test_the_hosted_block_lists_a_skipped_model_with_its_reason_and_the_token_budgets(data):
    text = ps.render_hosted(data)
    assert "* `v/c:free`: HTTP 403 not available in your region" in text
    assert "given 1,024 or 2,048 tokens" in text


def test_the_long_block_gives_its_own_baselines_and_counts_the_cut_reply_as_no_outcome(data):
    text = ps.render_long(data)
    assert "This is one longer policy, not a test of long policies." in text and "One policy of 49 rules" in text
    assert "| Qwen3-1.7B | 6 | 2 | 33.3% |" in text           # right on ids 0 and 2
    assert "| Always `full` (not a model) | 6 | 1 | 16.7% |" in text
    assert "| Always `deny`, the most common required outcome (not a model) | 6 | 3 | 50.0% |" in text
    assert "no outcome 1 (1 of them cut at the 32-token limit" in text
    assert "`full` 4, `partial` 1, `deny` 0" in text
    assert "Rule G49, listed last, decides a case:** no" in text


def test_the_long_block_reports_the_cases_that_do_not_require_full(data):
    text = ps.render_long(data)
    assert "required outcome is not `full` (5):** right on 1 of 5 (20.0%)" in text
    assert "`partial` 1 of 2, `deny` 0 of 3" in text
    assert "On the cases whose required outcome is `full` (1) it is right on 1." in text
    assert "band-edge 1 of 2, g49-exact 0 of 1, rule-cell 1 of 2, uniform 0 of 1" in text


def test_the_long_block_time_is_recomputed_from_the_rows(data):
    secs = [2.0 + i for i in range(6)]
    text = ps.render_long(data)
    assert f"median {sum(secs[2:4]) / 2:.1f} s (range 2.0 to 7.0)" in text and f"{sum(secs) / 60:.1f} minutes for the 6" in text


# ---- the results file ---------------------------------------------------------------------------

PROJECTION_BLOCK = f"{proj.BEGIN}\nrun size block, written by the other script\n{proj.END}"


def results_file(tmp_path, middle=""):
    parts = ["# Title", "hand-written intro", PROJECTION_BLOCK, "hand-written notes " + middle]
    for name in ps.BLOCKS:
        parts += [ps.begin_marker(name), "placeholder", ps.end_marker(name), f"hand-written after {name}"]
    out = tmp_path / "RESULTS.md"
    out.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return out


def test_splice_replaces_only_the_blocks_and_keeps_every_other_line(data, tmp_path):
    out = results_file(tmp_path)
    before = out.read_text().splitlines()
    new = ps.splice(out.read_text(), ps.render_all(data)).splitlines()
    assert "placeholder" not in new
    for kept in ("# Title", "hand-written intro", PROJECTION_BLOCK.splitlines()[0], "run size block, written by the other script",
                 proj.END, "hand-written after hospital".replace("hospital", "five-rule policy"),
                 "hand-written after hosted models", "hand-written after 49-rule policy"):
        assert kept in new
    assert new[:4] == before[:4]


def test_splice_twice_gives_the_same_file(data, tmp_path):
    out = results_file(tmp_path)
    once = ps.splice(out.read_text(), ps.render_all(data))
    assert ps.splice(once, ps.render_all(data)) == once


def test_splice_refuses_a_file_that_lacks_one_pair_of_markers(data, tmp_path):
    out = results_file(tmp_path)
    text = out.read_text().replace(ps.end_marker("hosted models"), "")
    with pytest.raises(UserError, match="'hosted models' block"):
        ps.splice(text, ps.render_all(data))


def test_splice_refuses_markers_in_the_wrong_order(data, tmp_path):
    out = results_file(tmp_path)
    text = out.read_text()
    b, e = ps.begin_marker("49-rule policy"), ps.end_marker("49-rule policy")
    swapped = text.replace(b, "@@").replace(e, b).replace("@@", e)
    with pytest.raises(UserError, match="49-rule policy"):
        ps.splice(swapped, ps.render_all(data))


def test_compare_passes_on_a_fresh_file_and_names_the_line_of_an_edited_number(data, tmp_path):
    out = results_file(tmp_path)
    fresh = ps.splice(out.read_text(), ps.render_all(data))
    assert len(ps.compare(fresh, ps.render_all(data), "RESULTS.md")) == 3
    edited = fresh.replace("| Qwen3-1.7B | 12 | 8 | 66.7% |", "| Qwen3-1.7B | 12 | 9 | 75.0% |")
    with pytest.raises(UserError, match=r"RESULTS.md line \d+ \(block 'five-rule policy'\) was edited or is out of date"):
        ps.compare(edited, ps.render_all(data), "RESULTS.md")


def test_compare_notices_a_block_that_lost_a_line(data, tmp_path):
    fresh = ps.splice(results_file(tmp_path).read_text(), ps.render_all(data))
    short = "\n".join(ln for ln in fresh.splitlines() if not ln.startswith("* **Time per case:**")) + "\n"
    with pytest.raises(UserError, match="49-rule policy"):
        ps.compare(short, ps.render_all(data), "RESULTS.md")


# ---- the command line -----------------------------------------------------------------------------

def run(folder, out, *extra):
    return ps.main(["--data-dir", str(folder), "--out", str(out), "--cases-run", "12", *extra])


def test_main_writes_then_check_passes_and_the_other_scripts_block_is_untouched(folder, tmp_path, capsys):
    out = results_file(tmp_path)
    assert run(folder, out) == 0
    assert "wrote 3 generated blocks" in capsys.readouterr().out
    assert PROJECTION_BLOCK in out.read_text()
    assert run(folder, out, "--check") == 0
    assert capsys.readouterr().out.count("matches a fresh recomputation") == 3


def test_main_check_fails_when_a_row_changes_after_the_blocks_were_written(folder, tmp_path, capsys):
    out = results_file(tmp_path)
    assert run(folder, out) == 0
    edit_rows(folder / "long_policy_results.jsonl", lambda r: r[1].update(reply="partial", parsed="partial", correct=True))
    capsys.readouterr()
    assert run(folder, out, "--check") == 1
    assert "was edited or is out of date" in capsys.readouterr().err


def test_main_does_not_write_when_the_markers_are_missing(folder, tmp_path, capsys):
    out = tmp_path / "RESULTS.md"
    out.write_text("# Title\nno markers\n")
    assert run(folder, out) == 1
    err = capsys.readouterr().err
    assert err.startswith("error:") and "markers" in err and ps.begin_marker("five-rule policy") in err
    assert out.read_text() == "# Title\nno markers\n"


def test_main_reports_a_missing_results_file_and_a_missing_data_folder(folder, tmp_path, capsys):
    assert run(folder, tmp_path / "nowhere.md") == 1
    assert "results file not found" in capsys.readouterr().err
    out = results_file(tmp_path)
    assert run(tmp_path / "no_such_folder", out) == 1
    assert capsys.readouterr().err.startswith("error:")


def test_main_check_does_not_write(folder, tmp_path):
    out = results_file(tmp_path)
    before = out.read_text()
    assert run(folder, out, "--check") == 1
    assert out.read_text() == before


def test_main_uses_the_cases_run_of_task_2_2_by_default():
    args = ps.build_parser().parse_args([])
    assert args.cases_run == proj.REDUCED_CASES == 150


# what the notes of task 4.2 quote, the cases they cite, and whether the 1.7B was right on them
QUOTED = [("which falls under **R5** (under 2 days out)", (9, 10, 22, 25), False),
          ("which falls under **R5** (under 2 days out)", (111, 146), True),
          ("**R5** applies to bookings under 2 days out", (38, 51, 62, 91, 100), False),
          ("**R3 standard fare, 14+", (6, 106), False)]


@pytest.mark.parametrize("fragment,case_ids,right", QUOTED)
def test_what_the_reading_notes_quote_is_in_the_replies_of_the_cases_they_cite(fragment, case_ids, right):
    notes = ps.DEFAULT_OUT.read_text(encoding="utf-8").split("### Wrong replies read by an AI (task 4.2, written by hand)")[1]
    notes = notes.split("<!-- BEGIN GENERATED")[0]
    assert fragment in notes
    rows = {r["case_id"]: r for r in map(json.loads, (ps.DATA_DIR / "policy_llm_results.jsonl").read_text().splitlines())
            if "provider" not in r and r["system"] == "qwen3-1.7b"}
    for cid in case_ids:
        assert fragment in rows[cid]["reply"] and rows[cid]["correct"] is right, cid
        assert re.search(rf"\b{cid}\b", notes), f"the notes do not cite case {cid}"


def another_process_is_writing(path):
    """True while another process holds the exclusive lock that `policy_llm_hosted.py` takes on the results file for
    the whole of its run. The script rewrites `policy_llm_hosted_models.json` only when the run ends, so until then the
    status file is behind the rows and `ps.main(["--check"])` correctly reports the disagreement: the invariant it
    checks has no meaning mid-run, and the check must not be read as a failure of the code under test."""
    with path.open("rb") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(f, fcntl.LOCK_UN)
        return False


def test_another_process_is_writing_sees_the_lock_the_hosted_script_takes(tmp_path):
    results = tmp_path / "policy_llm_results.jsonl"
    results.write_text("{}\n")
    assert another_process_is_writing(results) is False
    with results.open("a") as writer:                      # what policy_llm_hosted.main does for the length of a run
        fcntl.flock(writer, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert another_process_is_writing(results) is True
    assert another_process_is_writing(results) is False    # released when the run ends, and the check applies again
    assert results.read_text() == "{}\n"                   # looking does not change the file


def test_another_process_is_writing_is_a_separate_process_not_this_one(tmp_path):
    """flock locks belong to the open file, so a lock this test process holds through another descriptor is seen too."""
    results = tmp_path / "policy_llm_results.jsonl"
    results.write_text("")
    holder = subprocess.Popen([sys.executable, "-c", "import fcntl, sys, time\n"
                               f"f = open({str(results)!r}, 'a'); fcntl.flock(f, fcntl.LOCK_EX); print('locked', flush=True); time.sleep(30)"],
                              stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "locked"
        assert another_process_is_writing(results) is True
    finally:
        holder.kill()
        holder.wait()
    assert another_process_is_writing(results) is False


def test_the_committed_results_file_is_current():
    """The blocks in data/results/RESULTS_policy_llm.md are what the committed rows give."""
    if another_process_is_writing(ps.DATA_DIR / "policy_llm_results.jsonl"):
        pytest.skip("policy_llm_hosted.py is writing policy_llm_results.jsonl and rewrites policy_llm_hosted_models.json "
                    "only when its run ends; run this check again after it ends")
    assert ps.main(["--check"]) == 0
