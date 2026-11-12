"""Tests that the 2.1 probe log of the reason-first study agrees with the rows it describes
(`docs/policy_followup_plan.md`, task 2.1).

`data/results/26_policy_llm/policy_reason_probe.log` states, for Qwen3-1.7B on ids 0 to 19, the median seconds per case, the
number of replies without an Answer line, the number right and whether the stop rule applies. Those figures are recomputed here
from `policy_reason_results.jsonl`, so the log cannot drift from the rows. Task 2.2 appends more rows to the same file; only the
rows of Qwen3-1.7B with ids 0 to 19 are read, and a last line that is still being written is ignored.

No model is loaded. The tests run under the workshop interpreter.
"""
import copy
import json
import statistics
from pathlib import Path

import pytest

import policy_llm_reason as pr
import policy_llm_run as run

ROOT = Path(__file__).parent
CASE_DIR = ROOT / "data" / "results" / "26_policy_llm"
RESULTS = CASE_DIR / "policy_reason_results.jsonl"
PROBE_LOG = CASE_DIR / "policy_reason_probe.log"
SYSTEM = "qwen3-1.7b"
N = 20                  # the probe: ids 0 to 19
MEDIAN_LIMIT = 120      # seconds per case: the stop rule of task 2.1
NO_ANSWER_LIMIT = 5     # replies without an Answer line: the stop rule of task 2.1


def read_probe_rows(path: Path) -> list[dict]:
    """The rows of the probe: Qwen3-1.7B, ids below 20. A final line without a newline is a write in progress and is skipped."""
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    if lines and lines[-1] != "":
        lines = lines[:-1]
    rows = [json.loads(line) for line in lines if line.strip()]
    return [r for r in rows if r["system"] == SYSTEM and r["case_id"] < N]


def read_cases() -> dict[int, dict]:
    return {r["id"]: r for r in map(json.loads, (CASE_DIR / "cases.jsonl").read_text(encoding="utf-8").splitlines())}


def probe_problems(rows: list[dict], cases: dict[int, dict], log: str, template: str) -> list[str]:
    """Everything in which the rows and the log disagree, as one sentence each; an empty list means they agree."""
    problems: list[str] = []
    seen = [r["case_id"] for r in rows]
    missing = [i for i in range(N) if i not in seen]
    repeated = sorted({i for i in seen if seen.count(i) > 1})
    if missing:
        problems.append(f"no row for {SYSTEM} case id(s) {missing}")
    if repeated:
        problems.append(f"more than one row for {SYSTEM} case id(s) {repeated}")
    for r in rows:
        case = cases[r["case_id"]]
        if r["plain"] != case["plain"]:
            problems.append(f"case {r['case_id']}: plain is {r['plain']!r} in the row, {case['plain']!r} in cases.jsonl")
        want = run.prompt_hash(run.fill_prompt(template, case["case_text"]))
        if r["prompt_sha256"] != want:
            problems.append(f"case {r['case_id']}: prompt_sha256 is not the hash of the reason-first prompt for this case")
        if r["parsed"] != pr.parse_answer_line(r["reply"]):
            problems.append(f"case {r['case_id']}: parsed {r['parsed']!r} is not what the reading rule takes from the reply")
        if r["correct"] != (r["parsed"] == r["plain"]):
            problems.append(f"case {r['case_id']}: correct is {r['correct']} but parsed is {r['parsed']!r} and plain {r['plain']!r}")
    if problems:
        return problems       # the figures below are only meaningful over 20 sound rows
    median = statistics.median(r["seconds"] for r in rows)
    no_answer = sum(r["parsed"] is None for r in rows)
    right = sum(r["correct"] for r in rows)
    for needle in (f"median {median:.2f}", f"Replies without an Answer line: {no_answer} of {N}.",
                   f"right {right} of {N} ("):
        if needle not in log:
            problems.append(f"the log does not say {needle!r}")
    applies = median > MEDIAN_LIMIT or no_answer > NO_ANSWER_LIMIT
    says_stop_does_not_apply = "The stop rule does not apply" in log
    if applies == says_stop_does_not_apply:
        problems.append(f"the stop rule {'applies' if applies else 'does not apply'} (median {median:.2f}, {no_answer} without an "
                        f"Answer line) but the log says the opposite")
    return problems


@pytest.fixture(scope="module")
def inputs():
    template = run.read_cases(CASE_DIR / "cases.jsonl", CASE_DIR / "prompt.txt", CASE_DIR / "cases.meta.json")[0]
    return read_probe_rows(RESULTS), read_cases(), PROBE_LOG.read_text(encoding="utf-8"), pr.reason_template(template)


def test_the_committed_probe_log_agrees_with_the_rows(inputs):
    rows, cases, log, template = inputs
    assert len(rows) == N
    assert probe_problems(rows, cases, log, template) == []


def test_the_probe_stayed_inside_the_stop_rule_so_the_rest_may_run(inputs):
    rows, _, _, _ = inputs
    assert statistics.median(r["seconds"] for r in rows) <= MEDIAN_LIMIT
    assert sum(r["parsed"] is None for r in rows) <= NO_ANSWER_LIMIT


def test_a_changed_median_in_the_log_is_found(inputs):
    rows, cases, log, template = inputs
    median = f"median {statistics.median(r['seconds'] for r in rows):.2f}"
    problems = probe_problems(rows, cases, log.replace(median, "median 41.23", 1), template)
    assert problems == [f"the log does not say {median!r}"]


def test_a_changed_count_of_missing_answer_lines_is_found(inputs):
    rows, cases, log, template = inputs
    problems = probe_problems(rows, cases, log.replace("without an Answer line: 0 of 20.", "without an Answer line: 1 of 20."), template)
    assert problems == ["the log does not say 'Replies without an Answer line: 0 of 20.'"]


def test_a_changed_count_right_is_found(inputs):
    rows, cases, log, template = inputs
    problems = probe_problems(rows, cases, log.replace("right 19 of 20 (", "right 20 of 20 ("), template)
    assert problems == ["the log does not say 'right 19 of 20 ('"]


def test_a_missing_row_is_named(inputs):
    rows, cases, log, template = inputs
    problems = probe_problems([r for r in rows if r["case_id"] != 7], cases, log, template)
    assert problems == [f"no row for {SYSTEM} case id(s) [7]"]


def test_a_repeated_row_is_named(inputs):
    rows, cases, log, template = inputs
    problems = probe_problems(rows + [rows[3]], cases, log, template)
    assert problems == [f"more than one row for {SYSTEM} case id(s) [3]"]


def test_a_row_with_the_wrong_plain_outcome_is_named(inputs):
    rows, cases, log, template = inputs
    bad = copy.deepcopy(rows)
    bad[6]["plain"] = "full"                     # case 6 needs `partial`
    problems = probe_problems(bad, cases, log, template)
    assert any(p.startswith("case 6: plain is 'full' in the row, 'partial' in cases.jsonl") for p in problems)


def test_a_row_made_with_another_prompt_is_named(inputs):
    rows, cases, log, template = inputs
    problems = probe_problems(rows, cases, log, template.replace("R1 airline", "R1 the airline"))
    assert len(problems) == N and all("prompt_sha256" in p for p in problems)


def test_a_parsed_word_the_reply_does_not_give_is_named(inputs):
    rows, cases, log, template = inputs
    bad = copy.deepcopy(rows)
    bad[0]["parsed"], bad[0]["correct"] = "deny", False
    problems = probe_problems(bad, cases, log, template)
    assert any("case 0: parsed 'deny' is not what the reading rule takes" in p for p in problems)


def test_a_log_that_says_the_stop_rule_applies_when_it_does_not_is_found(inputs):
    rows, cases, log, template = inputs
    problems = probe_problems(rows, cases, log.replace("The stop rule does not apply", "The stop rule applies"), template)
    assert len(problems) == 1 and "but the log says the opposite" in problems[0]


def test_a_slow_probe_is_judged_by_the_stop_rule_of_the_plan(inputs):
    rows, cases, log, template = inputs
    slow = copy.deepcopy(rows)
    for r in slow:
        r["seconds"] = 130.0
    problems = probe_problems(slow, cases, log, template)
    assert "the stop rule applies (median 130.00, 0 without an Answer line) but the log says the opposite" in problems


def test_a_last_line_still_being_written_is_ignored(tmp_path):
    whole = [json.dumps({"system": SYSTEM, "case_id": 3}), json.dumps({"system": "qwen3-0.6b", "case_id": 3}),
             json.dumps({"system": SYSTEM, "case_id": 25})]
    path = tmp_path / "rows.jsonl"
    path.write_text("\n".join(whole) + "\n" + '{"system": "qwen3-1.7b", "case_i', encoding="utf-8")
    assert [r["case_id"] for r in read_probe_rows(path)] == [3]


def test_a_damaged_line_inside_the_file_is_an_error(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"system": "qwen3-1.7b", "case_id": 1}\n{not json}\n{"system": "qwen3-1.7b", "case_id": 2}\n', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        read_probe_rows(path)
