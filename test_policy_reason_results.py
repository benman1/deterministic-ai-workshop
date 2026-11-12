"""Tests that the reason-first results file is complete and sound (`docs/policy_followup_plan.md`, task 2.2).

Acceptance of 2.2: `data/results/26_policy_llm/policy_reason_results.jsonl` holds 150 rows per model (ids 0 to 149, one each),
and every row is checked against `cases.jsonl`: `plain` equals the case's `plain`, `prompt_sha256` is the hash of the filled
reason-first prompt for that case, `parsed` is what the reading rule of the plan takes from `reply`, and `correct` follows
from `parsed` and `plain`. A row outside ids 0 to 149 (the script reads all 300 cases when `--end` is not given) is an error.

`results_problems` returns one sentence per defect, naming the model and the case id, so that a missing row is found by name.
No model is loaded. The tests run under the workshop interpreter.
"""
import copy
import json
from pathlib import Path

import pytest

import policy_llm_reason as pr
import policy_llm_run as run

ROOT = Path(__file__).parent
CASE_DIR = ROOT / "data" / "results" / "26_policy_llm"
RESULTS = CASE_DIR / "policy_reason_results.jsonl"
SYSTEMS = ("qwen3-0.6b", "qwen3-1.7b")
N = 150                 # ids 0 to 149: the cases of the plan


def read_rows(path: Path) -> list[dict]:
    """All rows of the file. A final line without a newline is a write in progress and is skipped; a damaged line inside is an error."""
    lines = path.read_text(encoding="utf-8").split("\n")
    if lines and lines[-1] != "":
        lines = lines[:-1]
    return [json.loads(line) for line in lines if line.strip()]


def read_cases() -> dict[int, dict]:
    return {r["id"]: r for r in map(json.loads, (CASE_DIR / "cases.jsonl").read_text(encoding="utf-8").splitlines())}


def results_problems(rows: list[dict], cases: dict[int, dict], template: str,
                     systems: tuple[str, ...] = SYSTEMS, n: int = N) -> list[str]:
    """Everything wrong with the rows against the acceptance of task 2.2, one sentence each; an empty list means it holds.
    `systems` and `n` are the models and the number of cases the task names (task 2.3 passes one model and 40 cases)."""
    problems: list[str] = []
    for system in systems:
        mine = [r for r in rows if r["system"] == system]
        ids = [r["case_id"] for r in mine]
        missing = [i for i in range(n) if i not in ids]
        repeated = sorted({i for i in ids if ids.count(i) > 1})
        outside = sorted({i for i in ids if not 0 <= i < n})
        if missing:
            problems.append(f"{system}: no row for case id(s) {missing}")
        if repeated:
            problems.append(f"{system}: more than one row for case id(s) {repeated}")
        if outside:
            problems.append(f"{system}: row(s) for case id(s) {outside}, outside 0 to {n - 1}")
        for r in mine:
            cid = r["case_id"]
            if cid not in cases:
                continue
            case = cases[cid]
            tag = f"{system} case {cid}"
            if r["plain"] != case["plain"]:
                problems.append(f"{tag}: plain is {r['plain']!r} in the row, {case['plain']!r} in cases.jsonl")
            if r["prompt_sha256"] != run.prompt_hash(run.fill_prompt(template, case["case_text"])):
                problems.append(f"{tag}: prompt_sha256 is not the hash of the reason-first prompt for this case")
            if r["parsed"] != pr.parse_answer_line(r["reply"]):
                problems.append(f"{tag}: parsed {r['parsed']!r} is not what the reading rule takes from the reply")
            if r["correct"] != (r["parsed"] == r["plain"]):
                problems.append(f"{tag}: correct is {r['correct']} but parsed is {r['parsed']!r} and plain {r['plain']!r}")
    unknown = sorted({r["system"] for r in rows} - set(systems))
    if unknown:
        problems.append(f"rows of system(s) {unknown}, which this study does not run")
    return problems


@pytest.fixture(scope="module")
def inputs():
    template = run.read_cases(CASE_DIR / "cases.jsonl", CASE_DIR / "prompt.txt", CASE_DIR / "cases.meta.json")[0]
    return read_rows(RESULTS), read_cases(), pr.reason_template(template)


@pytest.fixture
def good(inputs):
    """A sound, complete set of rows made from the real cases (the real file may still be growing)."""
    _, cases, template = inputs
    rows = []
    for system in SYSTEMS:
        for cid in range(N):
            plain = cases[cid]["plain"]
            reply = f"**Rule that applies:** R1\nAnswer: {plain}"
            rows.append({"system": system, "case_id": cid, "plain": plain, "reply": reply, "parsed": plain, "correct": True,
                         "prompt_sha256": run.prompt_hash(run.fill_prompt(template, cases[cid]["case_text"]))})
    return rows, cases, template


def test_the_committed_results_hold_150_sound_rows_per_model(inputs):
    rows, cases, template = inputs
    assert results_problems(rows, cases, template) == []
    for system in SYSTEMS:
        assert sum(r["system"] == system for r in rows) == N


def test_complete_sound_rows_have_no_problems(good):
    rows, cases, template = good
    assert results_problems(rows, cases, template) == []


def test_a_missing_row_is_named_with_model_and_case(good):
    rows, cases, template = good
    rows = [r for r in rows if not (r["system"] == "qwen3-0.6b" and r["case_id"] == 7)]
    assert results_problems(rows, cases, template) == ["qwen3-0.6b: no row for case id(s) [7]"]


def test_a_model_with_no_rows_is_named_for_every_case(good):
    rows, cases, template = good
    problems = results_problems([r for r in rows if r["system"] == "qwen3-1.7b"], cases, template)
    assert len(problems) == 1 and problems[0].startswith("qwen3-0.6b: no row for case id(s) [0, 1, 2,") and "149]" in problems[0]


def test_a_repeated_row_is_named(good):
    rows, cases, template = good
    assert results_problems(rows + [rows[3]], cases, template) == ["qwen3-0.6b: more than one row for case id(s) [3]"]


def test_a_row_outside_the_150_cases_is_named(good):
    rows, cases, template = good
    extra = dict(rows[-1], case_id=150, plain=cases[150]["plain"], parsed=cases[150]["plain"],     # the cases file has 300; the plan has 150
                 prompt_sha256=run.prompt_hash(run.fill_prompt(template, cases[150]["case_text"])))
    assert results_problems(rows + [extra], cases, template) == ["qwen3-1.7b: row(s) for case id(s) [150], outside 0 to 149"]


def test_a_wrong_plain_outcome_is_named(good):
    rows, cases, template = good
    bad = copy.deepcopy(rows)
    bad[6]["plain"] = "full"                         # case 6 needs `partial`
    problems = results_problems(bad, cases, template)
    assert any(p.startswith("qwen3-0.6b case 6: plain is 'full' in the row, 'partial' in cases.jsonl") for p in problems)


def test_a_row_made_with_another_prompt_is_named(good):
    rows, cases, template = good
    problems = results_problems(rows, cases, template.replace("R1 airline", "R1 the airline"))
    assert len(problems) == 2 * N and all("prompt_sha256" in p for p in problems)


def test_a_parsed_word_the_reply_does_not_give_is_named(good):
    rows, cases, template = good
    bad = copy.deepcopy(rows)
    bad[0]["parsed"], bad[0]["correct"] = "deny", False
    problems = results_problems(bad, cases, template)
    assert problems == ["qwen3-0.6b case 0: parsed 'deny' is not what the reading rule takes from the reply"]


def test_a_correct_flag_that_disagrees_with_parsed_and_plain_is_named(good):
    rows, cases, template = good
    bad = copy.deepcopy(rows)
    bad[1]["correct"] = False
    assert results_problems(bad, cases, template) == [
        f"qwen3-0.6b case 1: correct is False but parsed is {bad[1]['parsed']!r} and plain {bad[1]['plain']!r}"]


def test_a_row_of_an_unknown_system_is_named(good):
    rows, cases, template = good
    problems = results_problems(rows + [dict(rows[0], system="gpt-x")], cases, template)
    assert problems == ["rows of system(s) ['gpt-x'], which this study does not run"]


def test_a_last_line_still_being_written_is_ignored(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps({"system": "qwen3-1.7b", "case_id": 3}) + "\n" + '{"system": "qwen3-1.7b", "case_i', encoding="utf-8")
    assert [r["case_id"] for r in read_rows(path)] == [3]


def test_a_damaged_line_inside_the_file_is_an_error(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"system": "qwen3-1.7b", "case_id": 1}\n{not json}\n{"system": "qwen3-1.7b", "case_id": 2}\n', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        read_rows(path)
