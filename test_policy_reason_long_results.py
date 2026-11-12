"""Tests that the reason-first results on the 49-rule policy are complete and sound
(`docs/policy_followup_plan.md`, task 2.3).

Acceptance of 2.3: `data/results/26_policy_llm/policy_reason_long_results.jsonl` holds 40 rows (ids 0 to 39 of
`long_cases.jsonl`, one each, Qwen3-1.7B only), each checked against the case file: `plain` equals the case's `plain`,
`prompt_sha256` is the hash of the long reason-first prompt filled with the case, `parsed` is what the reading rule takes
from `reply`, and `correct` follows from `parsed` and `plain`. The alternative the plan allows is a log line saying that
the stop rule of 2.1 applied (median above 150 seconds per case); then the file may hold fewer rows and the log says why.

The row checks are those of `test_policy_reason_results.results_problems`, given one model and 40 cases. No model is
loaded. The tests run under the workshop interpreter.
"""
import json
from pathlib import Path

import pytest

import policy_llm_reason as pr
import policy_llm_run as run
from ncm_generate import median_seconds
from test_policy_reason_results import read_rows, results_problems

ROOT = Path(__file__).parent
CASE_DIR = ROOT / "data" / "results" / "26_policy_llm"
LONG_RESULTS = CASE_DIR / "policy_reason_long_results.jsonl"
LONG_LOG = CASE_DIR / "policy_reason_long_run.log"
SYSTEMS = ("qwen3-1.7b",)
N = 40                  # ids 0 to 39 of long_cases.jsonl
STOP_SECONDS = 150      # the stop rule of 2.3: a median above this many seconds per case stops the run


def long_inputs():
    template, rows = run.read_cases(CASE_DIR / "long_cases.jsonl", CASE_DIR / "long_prompt.txt", CASE_DIR / "long_cases.meta.json")
    return {r["id"]: r for r in rows}, pr.reason_template(template)


def problems(rows, cases, template):
    return results_problems(rows, cases, template, systems=SYSTEMS, n=N)


def stop_sentence(rows):
    """The sentence the log must hold when the run stopped early: the median is recomputed from the rows."""
    k = len(rows)
    return (f"stop rule of 2.1 applied: median {median_seconds(rows):.2f} s per case over cases 0 to {k - 1}, "
            f"above {STOP_SECONDS} s; cases {k} to {N - 1} not run")


def acceptance_problems(rows, cases, template, log_text):
    """Task 2.3 holds when the file has 40 sound rows, or when it has the first k < 40 sound rows and the log states, in
    the form `stop_sentence` gives, that the median over them is above 150 s. Everything else is named."""
    if len(rows) >= N:
        return problems(rows, cases, template)
    if not rows:
        return [f"{SYSTEMS[0]}: no rows, and a run that wrote none has no median to state the stop rule from"]
    out = results_problems(rows, cases, template, systems=SYSTEMS, n=len(rows))     # the first k cases, one each
    med = median_seconds(rows)
    if med <= STOP_SECONDS:
        out.append(f"{len(rows)} rows, not {N}, and the median is {med:.2f} s, not above {STOP_SECONDS}: "
                   f"the stop rule does not apply, so cases {len(rows)} to {N - 1} are still to run")
    elif stop_sentence(rows) not in log_text:
        out.append(f"{len(rows)} rows, not {N}, and the log does not say: {stop_sentence(rows)!r}")
    return out


@pytest.fixture(scope="module")
def inputs():
    cases, template = long_inputs()
    return read_rows(LONG_RESULTS), cases, template


@pytest.fixture
def good():
    """A sound, complete set of rows made from the real long cases."""
    cases, template = long_inputs()
    rows = []
    for cid in range(N):
        plain = cases[cid]["plain"]
        rows.append({"system": "qwen3-1.7b", "case_id": cid, "plain": plain, "reply": f"**Rule that applies:** G0.0.0\nAnswer: {plain}",
                     "parsed": plain, "correct": True,
                     "prompt_sha256": run.prompt_hash(run.fill_prompt(template, cases[cid]["case_text"]))})
    return rows, cases, template


def test_the_committed_results_meet_the_acceptance_of_2_3(inputs):
    rows, cases, template = inputs
    assert acceptance_problems(rows, cases, template, LONG_LOG.read_text(encoding="utf-8")) == []
    assert {r["system"] for r in rows} == set(SYSTEMS) and 0 < len(rows) <= N


def test_the_rows_were_made_with_the_long_reason_prompt_not_the_five_rule_one(inputs):
    rows, cases, template = inputs
    five_rule = pr.reason_template(run.read_cases(run.DEFAULT_CASES, run.DEFAULT_PROMPT, run.DEFAULT_META)[0])
    assert template != five_rule
    assert {r["prompt_sha256"] for r in rows} <= {run.prompt_hash(run.fill_prompt(template, c["case_text"])) for c in cases.values()}


def test_complete_sound_rows_have_no_problems(good):
    rows, cases, template = good
    assert problems(rows, cases, template) == []


def test_a_missing_row_is_named_with_model_and_case(good):
    rows, cases, template = good
    assert problems([r for r in rows if r["case_id"] != 17], cases, template) == ["qwen3-1.7b: no row for case id(s) [17]"]


def test_an_empty_file_names_every_case(good):
    _, cases, template = good
    out = problems([], cases, template)
    assert len(out) == 1 and out[0].startswith("qwen3-1.7b: no row for case id(s) [0, 1, 2,") and "39]" in out[0]


def test_a_row_outside_the_40_cases_is_named(good):
    rows, cases, template = good
    extra = dict(rows[-1], case_id=40, plain=cases[40]["plain"], parsed=cases[40]["plain"],       # the cases file has 100; the plan has 40
                 prompt_sha256=run.prompt_hash(run.fill_prompt(template, cases[40]["case_text"])))
    assert problems(rows + [extra], cases, template) == ["qwen3-1.7b: row(s) for case id(s) [40], outside 0 to 39"]


def test_a_row_of_the_small_model_is_named_because_2_3_runs_one_model_only(good):
    rows, cases, template = good
    assert problems(rows + [dict(rows[0], system="qwen3-0.6b")], cases, template) == [
        "rows of system(s) ['qwen3-0.6b'], which this study does not run"]


def test_a_row_made_with_the_five_rule_reason_prompt_is_named(good):
    rows, cases, _ = good
    five_rule = pr.reason_template(run.read_cases(run.DEFAULT_CASES, run.DEFAULT_PROMPT, run.DEFAULT_META)[0])
    out = problems(rows, cases, five_rule)
    assert len(out) == N and all("prompt_sha256" in p for p in out)


def test_a_parsed_word_the_reply_does_not_give_is_named(good):
    rows, cases, template = good
    rows[2] = dict(rows[2], parsed="deny" if rows[2]["plain"] != "deny" else "full", correct=False)
    assert problems(rows, cases, template) == [
        f"qwen3-1.7b case 2: parsed {rows[2]['parsed']!r} is not what the reading rule takes from the reply"]


def test_the_local_reader_skips_a_last_line_still_being_written(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps({"system": "qwen3-1.7b", "case_id": 0}) + "\n" + '{"system": "qwen3-1.7b", "ca', encoding="utf-8")
    assert [r["case_id"] for r in read_rows(path)] == [0]


# ---- the stop-rule alternative ----------------------------------------------------------------

def slow(rows, k, seconds):
    return [dict(r, seconds=seconds) for r in rows[:k]]


def test_forty_sound_rows_need_no_log_line(good):
    rows, cases, template = good
    assert acceptance_problems(rows, cases, template, "") == []


def test_fewer_rows_with_the_true_stop_sentence_in_the_log_meet_the_acceptance(good):
    rows, cases, template = good
    five = slow(rows, 5, 300.0)
    log = "x\n# written by hand: " + stop_sentence(five) + "\ny\n"
    assert acceptance_problems(five, cases, template, log) == []


def test_fewer_rows_without_the_stop_sentence_are_named(good):
    rows, cases, template = good
    five = slow(rows, 5, 300.0)
    out = acceptance_problems(five, cases, template, "median seconds per case: 300.00\n")
    assert len(out) == 1 and out[0].startswith("5 rows, not 40, and the log does not say:")


def test_a_stop_sentence_with_another_median_is_not_accepted(good):
    rows, cases, template = good
    five = slow(rows, 5, 300.0)
    wrong = stop_sentence(slow(rows, 5, 400.0))
    assert len(acceptance_problems(five, cases, template, wrong)) == 1


def test_fewer_rows_with_a_median_at_or_below_150_do_not_meet_the_stop_rule(good):
    rows, cases, template = good
    for seconds in (150.0, 90.0):                                  # the rule is "above 150": 150 itself does not stop
        few = slow(rows, 5, seconds)
        out = acceptance_problems(few, cases, template, stop_sentence(few))
        assert len(out) == 1 and "the stop rule does not apply" in out[0] and "cases 5 to 39 are still to run" in out[0]


def test_a_gap_among_the_first_rows_is_named_even_when_the_stop_rule_applies(good):
    rows, cases, template = good
    four = slow([r for r in rows[:5] if r["case_id"] != 2], 4, 300.0)           # ids 0, 1, 3, 4
    out = acceptance_problems(four, cases, template, stop_sentence(four))
    assert out == ["qwen3-1.7b: no row for case id(s) [2]", "qwen3-1.7b: row(s) for case id(s) [4], outside 0 to 3"]


def test_no_rows_at_all_are_named(good):
    _, cases, template = good
    assert len(acceptance_problems([], cases, template, "")) == 1
