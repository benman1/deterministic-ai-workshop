"""Tests for policy_llm_firsttoken.py: the reversed prompt, the first-token record and the run loop
(`docs/policy_followup_plan.md`, task 1.2).

The models need torch and 1.4 to 3.8 GB of weights, so these tests use a fake scorer with the same interface.
"""
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

import policy_llm_firsttoken as ft
import policy_llm_run as pr
import qwen_generate as qg
from ncm_generate import UserError

ROOT = Path(__file__).parent
SCRIPT = ROOT / "policy_llm_firsttoken.py"
CASE_DIR = ROOT / "data" / "results" / "26_policy_llm"
TEMPLATE = ("Rules.\n- R1 airline cancelled: refund in full\n" + ft.LEGEND_ORIGINAL + "\n\n{case}\n\n"
            + ft.LAST_ORIGINAL + "\n")
TOKEN_IDS = {"full": 11, "partial": 22, "deny": 33}
FULLISH = {"full": 0.9, "partial": 0.06, "deny": 0.03}


class Recorder:
    """A text stream that remembers every write and every flush, in order."""

    def __init__(self):
        self.events = []

    def write(self, text):
        self.events.append(("write", text))
        return len(text)

    def flush(self):
        self.events.append(("flush", None))

    @property
    def lines(self):
        return "".join(t for k, t in self.events if k == "write").splitlines()


def case_rows(n=6):
    """Cases in the shape policy_llm_cases.py writes. Even ids are full, odd ids are deny."""
    return [{"id": i, "days": 20 + i, "flex": False, "airline": False, "plain": "full" if i % 2 == 0 else "deny",
             "source": "generator", "case_text": f"Case sentence {i}."} for i in range(n)]


def make_files(tmp_path, rows=None, template=TEMPLATE):
    """cases.jsonl, prompt.txt and a matching cases.meta.json."""
    rows = case_rows() if rows is None else rows
    cases_b = "".join(json.dumps(r) + "\n" for r in rows).encode()
    cases, prompt, meta = tmp_path / "cases.jsonl", tmp_path / "prompt.txt", tmp_path / "cases.meta.json"
    cases.write_bytes(cases_b)
    prompt.write_bytes(template.encode())
    meta.write_text(json.dumps({"cases_sha256": hashlib.sha256(cases_b).hexdigest(),
                                "prompt_sha256": hashlib.sha256(template.encode()).hexdigest()}))
    return cases, prompt, meta


def argv_for(files, out, *extra):
    cases, prompt, meta = files
    return ["--cases", str(cases), "--prompt", str(prompt), "--meta", str(meta), "--out", str(out), *extra]


def fake_scorer(system="qwen3-0.6b", overrides=None, fail_on=(), top_id=11):
    """score() gives FULLISH with `full` on top, or overrides[key found in the prompt]; a poisoned word raises."""
    seen = []

    def score(prompt):
        seen.append(prompt)
        for word in fail_on:
            if word in prompt:
                raise RuntimeError(f"boom on {word}")
        result = ft.FirstToken(dict(FULLISH), top_id, "full", 0.9)
        for key, value in (overrides or {}).items():
            if key in prompt:
                result = value
        return result

    scorer = ft.Scorer(system=system, model_id=qg.SYSTEMS[system], score=score, token_ids=dict(TOKEN_IDS), label="fake")
    score.seen = seen
    return scorer


def loader_for(scorer_by_system):
    """A loader that returns the fake scorer of the system and remembers which systems it was asked for."""
    asked = []

    def loader(args, system):
        asked.append(system)
        return scorer_by_system[system]

    loader.asked = asked
    return loader


def read_out(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# ---- the reversed prompt ----------------------------------------------------------------------

def test_reversed_template_swaps_the_outcomes_in_the_legend_and_the_last_line_only():
    out = ft.reversed_template(TEMPLATE)
    old, new = TEMPLATE.splitlines(), out.splitlines()
    assert len(old) == len(new)
    changed = [(a, b) for a, b in zip(old, new) if a != b]
    assert changed == [(ft.LEGEND_ORIGINAL, ft.LEGEND_REVERSED), (ft.LAST_ORIGINAL, ft.LAST_REVERSED)]
    assert out.endswith("\n") and "{case}" in out


def test_the_reversed_lines_name_the_same_outcomes_in_the_opposite_order():
    assert ft.LEGEND_REVERSED == "Outcomes: deny is no refund, partial is half the fare, full is a full refund."
    assert ft.LAST_REVERSED == "Answer with one word: deny, partial or full."
    # the same three clauses, reversed
    clauses = lambda s: [c.strip(" .") for c in s.split(":", 1)[1].split(",")]
    assert clauses(ft.LEGEND_REVERSED) == clauses(ft.LEGEND_ORIGINAL)[::-1]


def test_reversed_template_keeps_the_line_endings_it_was_given():
    crlf = TEMPLATE.replace("\n", "\r\n")
    out = ft.reversed_template(crlf)
    assert out.count("\r\n") == crlf.count("\r\n") and out.replace("\r\n", "\n") == ft.reversed_template(TEMPLATE)


def test_reversed_template_without_a_trailing_newline():
    out = ft.reversed_template(TEMPLATE.rstrip("\n"))
    assert out.endswith(ft.LAST_REVERSED) and not out.endswith("\n")


@pytest.mark.parametrize("prompt, fragment", [
    (TEMPLATE.replace(ft.LEGEND_ORIGINAL + "\n", ""), "legend"),                             # legend missing
    (TEMPLATE + ft.LEGEND_ORIGINAL + "\n", "legend"),                                       # legend twice
    (TEMPLATE.replace(ft.LAST_ORIGINAL, "Answer in one word."), "last line"),               # other last line
    (TEMPLATE + "Thanks.\n", "last line"),                                                  # last line not the instruction
    ("", "legend"),
])
def test_reversed_template_refuses_a_prompt_without_the_expected_lines(prompt, fragment):
    with pytest.raises(UserError, match=fragment):
        ft.reversed_template(prompt)


def test_the_real_prompt_gives_a_reversed_prompt_that_differs_in_two_lines():
    template = (CASE_DIR / "prompt.txt").read_text(encoding="utf-8")
    out = ft.order_templates(template)
    assert out["original"] == template
    old, new = template.splitlines(), out["reversed"].splitlines()
    assert len(old) == len(new) == 11
    assert [i for i, (a, b) in enumerate(zip(old, new)) if a != b] == [6, 10]       # the legend and the last line
    assert new[-1] == "Answer with one word: deny, partial or full."
    assert "Outcomes: deny is no refund, partial is half the fare, full is a full refund." in new


# ---- the record -------------------------------------------------------------------------------

@pytest.mark.parametrize("probs", [
    {"full": 1.2, "partial": 0.0, "deny": 0.0},
    {"full": -0.1, "partial": 0.0, "deny": 0.0},
    {"full": float("nan"), "partial": 0.0, "deny": 0.0},
    {"full": float("inf"), "partial": 0.0, "deny": 0.0},
    {"full": 1, "partial": 0.0, "deny": 0.0},                    # not a float
    {"full": 0.9, "partial": 0.06},                              # one missing
    {"full": 0.9, "partial": 0.06, "deny": 0.03, "other": 0.01},  # one too many
])
def test_check_probs_refuses_what_is_not_a_probability_for_each_outcome(probs):
    with pytest.raises(ValueError):
        ft.check_probs(probs)


def test_check_probs_accepts_the_ends_of_the_range():
    ft.check_probs({"full": 0.0, "partial": 1.0, "deny": 0.0})


def test_make_record_fields_and_top_outcome():
    scorer = fake_scorer()
    row = case_rows()[1]
    prompt = pr.fill_prompt(TEMPLATE, row["case_text"])
    rec = ft.make_record(scorer, row, "reversed", prompt,
                         ft.FirstToken({"full": 0.25, "partial": 0.5, "deny": 1e-9}, 22, "partial", 0.5), 1.23456)
    assert rec == {"system": "qwen3-0.6b", "model": "Qwen/Qwen3-0.6B", "case_id": 1, "order": "reversed", "plain": "deny",
                   "p_full": 0.25, "p_partial": 0.5, "p_deny": 1e-9, "top_token": "partial", "top_token_id": 22,
                   "top_prob": 0.5, "top_outcome": "partial", "seconds": 1.235, "prompt_sha256": pr.prompt_hash(prompt)}


def test_make_record_keeps_six_significant_digits_so_a_tiny_probability_is_not_zero():
    scorer = fake_scorer()
    rec = ft.make_record(scorer, case_rows()[0], "original", "p",
                         ft.FirstToken({"full": 0.99999949, "partial": 1.23456789e-7, "deny": 3e-12}, 11, "full", 0.99999949), 0.1)
    assert (rec["p_full"], rec["p_partial"], rec["p_deny"]) == (0.999999, 1.23457e-07, 3e-12)


def test_make_record_has_no_outcome_when_the_top_token_is_something_else():
    scorer = fake_scorer()
    rec = ft.make_record(scorer, case_rows()[0], "original", "p",
                         ft.FirstToken({"full": 0.1, "partial": 0.0, "deny": 0.0}, 999, "The", 0.8), 0.1)
    assert rec["top_outcome"] is None and rec["top_token"] == "The" and rec["top_token_id"] == 999


def test_make_record_refuses_a_top_probability_outside_the_range():
    with pytest.raises(ValueError):
        ft.make_record(fake_scorer(), case_rows()[0], "original", "p", ft.FirstToken(dict(FULLISH), 11, "full", 1.5), 0.1)


def test_top_outcome_matches_ids():
    assert [ft.top_outcome(i, TOKEN_IDS) for i in (11, 22, 33, 44)] == ["full", "partial", "deny", None]


# ---- the loop ---------------------------------------------------------------------------------

def run(rows=None, scorer=None, done=frozenset()):
    scorer = scorer or fake_scorer()
    sink, log = Recorder(), Recorder()
    res = ft.run_cases(scorer, ft.order_templates(TEMPLATE), case_rows(4) if rows is None else rows, sink, log, done)
    return scorer, res, sink, log


def test_each_case_gets_one_pass_per_order_and_one_log_line():
    scorer, res, sink, log = run()
    assert res.skipped == []
    assert [(r["case_id"], r["order"]) for r in res.records] == [(i, o) for i in range(4) for o in ft.ORDERS]
    assert len(sink.lines) == 8 and len(log.lines) == 4
    assert [json.loads(l)["order"] for l in sink.lines] == ["original", "reversed"] * 4
    # the two prompts of a case differ only in the two reversed lines
    assert len(scorer.score.seen) == 8
    assert scorer.score.seen[0] == TEMPLATE.replace("{case}", "Case sentence 0.")
    assert ft.LAST_REVERSED in scorer.score.seen[1] and ft.LAST_ORIGINAL not in scorer.score.seen[1]


def test_every_row_and_every_log_line_is_flushed_at_once():
    _, _, sink, log = run()
    for rec in (sink, log):
        kinds = [k for k, _ in rec.events]
        assert kinds[0] == "write" and kinds[-1] == "flush"
        assert all(not (a == "write" and b == "write") for a, b in zip(kinds, kinds[1:]))


def test_the_log_line_names_the_case_both_orders_and_the_running_count():
    _, _, _, log = run()
    first, second = log.lines[0], log.lines[1]
    assert first.startswith("[1/4] qwen3-0.6b case 0 (days 20, standard, customer), plain full: original: full 0.900 partial 0.060 deny 0.030, top 'full' 0.900 | reversed: ")
    assert "full is the top token on cases that are not full so far: original 0/0; reversed 0/0" in first
    assert second.startswith("[2/4] qwen3-0.6b case 1") and "original 1/1; reversed 1/1" in second   # case 1 is deny, full is on top


def test_a_case_whose_top_token_is_not_full_is_not_counted_as_full():
    top_deny = ft.FirstToken({"full": 0.1, "partial": 0.1, "deny": 0.7}, 33, "deny", 0.7)
    _, res, _, log = run(scorer=fake_scorer(overrides={ft.LAST_REVERSED: top_deny}))
    assert [(r["case_id"], r["order"], r["top_outcome"]) for r in res.records[2:4]] == [(1, "original", "full"), (1, "reversed", "deny")]
    assert "original 1/1; reversed 0/1" in log.lines[1]


def test_pairs_already_done_are_not_asked_again():
    scorer, res, sink, log = run(done=frozenset({(0, "original"), (0, "reversed"), (1, "original")}))
    assert [(r["case_id"], r["order"]) for r in res.records] == [(1, "reversed"), (2, "original"), (2, "reversed"),
                                                                  (3, "original"), (3, "reversed")]
    assert len(scorer.score.seen) == 5 and len(log.lines) == 3 and log.lines[0].startswith("[2/4] qwen3-0.6b case 1")


def test_a_case_that_raises_is_logged_and_the_run_goes_on():
    scorer, res, sink, log = run(scorer=fake_scorer(fail_on=("sentence 1.",)))
    assert [(c, o) for c, o, _ in res.skipped] == [(1, "original"), (1, "reversed")]
    assert res.skipped[0][2] == "RuntimeError: boom on sentence 1."
    assert sorted({r["case_id"] for r in res.records}) == [0, 2, 3] and len(sink.lines) == 6
    assert "SKIP qwen3-0.6b case 1 original: RuntimeError: boom on sentence 1." in log.lines
    assert any(line.startswith("[2/4] qwen3-0.6b case 1") and "original: SKIPPED | reversed: SKIPPED" in line for line in log.lines)


def test_one_failed_order_keeps_the_other_row():
    bad = ft.FirstToken({"full": 0.5, "partial": 0.0, "deny": 7.0}, 11, "full", 0.5)
    _, res, sink, log = run(scorer=fake_scorer(overrides={ft.LAST_REVERSED: bad}), rows=case_rows(2))
    assert [(r["case_id"], r["order"]) for r in res.records] == [(0, "original"), (1, "original")]
    assert [(c, o) for c, o, _ in res.skipped] == [(0, "reversed"), (1, "reversed")]
    assert "ValueError: probability of 'deny' is 7.0" in res.skipped[0][2] and len(sink.lines) == 2


def test_a_nan_probability_is_skipped_not_written():
    nan = ft.FirstToken({"full": math.nan, "partial": 0.0, "deny": 0.0}, 11, "full", 0.5)
    _, res, sink, _ = run(scorer=fake_scorer(overrides={"sentence 0.": nan}), rows=case_rows(1))
    assert res.records == [] and len(res.skipped) == 2 and sink.lines == []


def test_the_report_counts_rows_full_on_top_and_non_outcome_tokens():
    top_other = ft.FirstToken({"full": 0.1, "partial": 0.1, "deny": 0.1}, 999, "The", 0.7)
    _, res, _, _ = run(scorer=fake_scorer(overrides={"sentence 3.": top_other}))
    log = Recorder()
    ft.report("qwen3-0.6b", res.records, res.skipped, log)
    text = "\n".join(log.lines)
    assert "qwen3-0.6b: rows written: 8" in text
    assert ("qwen3-0.6b, original: 4 rows; mean p(full) on 2 cases that are not full: 0.5000; top token is full on 1 of 2 "
            "of them, on 3 of 4 cases; top token is not an outcome word on 1") in text      # case 3 is deny with a non-outcome top
    assert "median seconds per forward pass:" in text and "skipped: 0" in text


def test_the_report_names_the_skipped_cases_and_handles_no_rows():
    log = Recorder()
    ft.report("qwen3-1.7b", [], [(4, "original", "x"), (4, "reversed", "x"), (9, "original", "x")], log)
    text = "\n".join(log.lines)
    assert "rows written: 0" in text and "n/a" in text and "skipped: 3 (cases 4, 4, 9)" in text


# ---- reading an existing output ---------------------------------------------------------------

def test_read_done_returns_system_case_order_and_hash(tmp_path):
    path = tmp_path / "out.jsonl"
    path.write_text(json.dumps({"system": "qwen3-1.7b", "case_id": 3, "order": "reversed", "prompt_sha256": "abc"}) + "\n\n")
    assert ft.read_done(path) == {("qwen3-1.7b", 3, "reversed"): "abc"}


@pytest.mark.parametrize("line", [
    "not json",
    json.dumps({"system": "gpt", "case_id": 3, "order": "original", "prompt_sha256": "a"}),         # unknown system
    json.dumps({"system": "qwen3-1.7b", "case_id": 3, "order": "sideways", "prompt_sha256": "a"}),  # unknown order
    json.dumps({"system": "qwen3-1.7b", "case_id": 3, "prompt_sha256": "a"}),                       # a row of the one-word run
    json.dumps({"system": "qwen3-1.7b", "case_id": 3, "order": "original", "prompt_sha256": 5}),
])
def test_read_done_stops_on_a_damaged_or_foreign_line(tmp_path, line):
    path = tmp_path / "out.jsonl"
    path.write_text(line + "\n")
    with pytest.raises(UserError, match="line 1"):
        ft.read_done(path)


# ---- main -------------------------------------------------------------------------------------

def both_scorers():
    return {"qwen3-0.6b": fake_scorer("qwen3-0.6b"), "qwen3-1.7b": fake_scorer("qwen3-1.7b")}


def test_main_writes_two_rows_per_system_and_case_smaller_model_first(tmp_path):
    files, out, log = make_files(tmp_path), tmp_path / "out.jsonl", Recorder()
    loader = loader_for(both_scorers())
    assert ft.main(argv_for(files, out), loader=loader, log=log) == 0
    rows = read_out(out)
    assert loader.asked == ["qwen3-0.6b", "qwen3-1.7b"]
    assert len(rows) == 2 * 2 * 6 and [r["system"] for r in rows[:12]] == ["qwen3-0.6b"] * 12
    assert {(r["system"], r["case_id"], r["order"]) for r in rows} == {(s, i, o) for s in qg.SYSTEMS for i in range(6) for o in ft.ORDERS}
    assert sum(l.startswith("[") for l in log.lines) == 12
    assert any("machine before the run:" in l and "swap" in l for l in log.lines)
    assert any(l.startswith("qwen3-0.6b: model: fake") for l in log.lines)


def test_main_default_range_is_the_cases_of_the_plan_when_the_file_has_more(tmp_path):
    files, out, log = make_files(tmp_path, rows=case_rows(160)), tmp_path / "out.jsonl", Recorder()
    assert ft.main(argv_for(files, out, "--system", "qwen3-0.6b"), loader=loader_for(both_scorers()), log=log) == 0
    ids = sorted({r["case_id"] for r in read_out(out)})
    assert ids == list(range(150)) and any("cases 0..149 (150 of 160)" in l for l in log.lines)


def test_main_n_and_start_pick_the_range(tmp_path):
    files, out = make_files(tmp_path), tmp_path / "out.jsonl"
    assert ft.main(argv_for(files, out, "--system", "qwen3-1.7b", "--start", "2", "--n", "3"),
                   loader=loader_for(both_scorers()), log=Recorder()) == 0
    assert sorted({r["case_id"] for r in read_out(out)}) == [2, 3, 4] and {r["system"] for r in read_out(out)} == {"qwen3-1.7b"}


def test_main_resume_adds_only_what_is_missing(tmp_path):
    files, out = make_files(tmp_path), tmp_path / "out.jsonl"
    assert ft.main(argv_for(files, out, "--system", "qwen3-0.6b", "--n", "2"), loader=loader_for(both_scorers()), log=Recorder()) == 0
    # a crash between the two orders of case 1 left one row of it
    lines = out.read_text().splitlines()
    out.write_text("\n".join(lines[:3]) + "\n")
    scorers = both_scorers()
    assert ft.main(argv_for(files, out, "--system", "qwen3-0.6b", "--resume"), loader=loader_for(scorers), log=Recorder()) == 0
    rows = read_out(out)
    keys = [(r["system"], r["case_id"], r["order"]) for r in rows]
    assert len(keys) == len(set(keys)) == 12                                   # no pair twice
    assert len(scorers["qwen3-0.6b"].score.seen) == 12 - 3                     # only the 9 missing passes ran


def test_main_with_everything_done_loads_no_model(tmp_path):
    files, out, log = make_files(tmp_path), tmp_path / "out.jsonl", Recorder()
    assert ft.main(argv_for(files, out, "--system", "qwen3-0.6b"), loader=loader_for(both_scorers()), log=Recorder()) == 0
    loader = loader_for(both_scorers())
    assert ft.main(argv_for(files, out, "--system", "qwen3-0.6b", "--resume"), loader=loader, log=log) == 0
    assert loader.asked == [] and any(l.startswith("nothing to do") for l in log.lines)


def refuses(capsys, tmp_path, argv, loader=None, fragment=""):
    loader = loader or loader_for(both_scorers())
    assert ft.main(argv, loader=loader, log=Recorder()) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: ") and fragment in err and err.count("\n") == 1
    assert loader.asked == []                                                 # no model was loaded
    return err


def test_main_stops_before_a_model_loads_when_the_prompt_changed(tmp_path, capsys):
    files, out = make_files(tmp_path), tmp_path / "out.jsonl"
    files[1].write_text(TEMPLATE + "One more line.\n")
    refuses(capsys, tmp_path, argv_for(files, out), fragment="SHA-256 mismatch")
    assert not out.exists()


def test_main_stops_before_a_model_loads_when_the_cases_changed(tmp_path, capsys):
    files, out = make_files(tmp_path), tmp_path / "out.jsonl"
    files[0].write_text(files[0].read_text().replace("Case sentence 1.", "Another sentence."))
    refuses(capsys, tmp_path, argv_for(files, out), fragment="SHA-256 mismatch")
    assert not out.exists()


def test_main_stops_when_the_prompt_has_no_legend_to_reverse(tmp_path, capsys):
    template = TEMPLATE.replace(ft.LEGEND_ORIGINAL + "\n", "")
    files, out = make_files(tmp_path, template=template), tmp_path / "out.jsonl"
    refuses(capsys, tmp_path, argv_for(files, out), fragment="legend")
    assert not out.exists()


def test_main_refuses_an_existing_output_without_resume_and_leaves_it_alone(tmp_path, capsys):
    files, out = make_files(tmp_path), tmp_path / "out.jsonl"
    out.write_text("keep me\n")
    refuses(capsys, tmp_path, argv_for(files, out), fragment="already exists")
    assert out.read_text() == "keep me\n"


def test_main_resume_refuses_rows_made_with_another_prompt(tmp_path, capsys):
    files, out = make_files(tmp_path), tmp_path / "out.jsonl"
    assert ft.main(argv_for(files, out, "--system", "qwen3-0.6b", "--n", "2"), loader=loader_for(both_scorers()), log=Recorder()) == 0
    rows = read_out(out)
    rows[1]["prompt_sha256"] = "0" * 16                                        # the reversed prompt of case 0, changed
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    before = out.read_text()
    refuses(capsys, tmp_path, argv_for(files, out, "--resume"), fragment="different prompt")
    assert out.read_text() == before


def test_main_resume_refuses_rows_of_the_one_word_run(tmp_path, capsys):
    files, out = make_files(tmp_path), tmp_path / "out.jsonl"
    out.write_text(json.dumps({"system": "qwen3-0.6b", "case_id": 0, "reply": "full", "parsed": "full",
                               "prompt_sha256": pr.prompt_hash(pr.fill_prompt(TEMPLATE, "Case sentence 0."))}) + "\n")
    refuses(capsys, tmp_path, argv_for(files, out, "--resume"), fragment="not a first-token record")


@pytest.mark.parametrize("extra, fragment", [
    (("--end", "3", "--n", "2"), "--end or --n"),
    (("--start", "-1"), "--start must be 0 or more"),
    (("--start", "5", "--end", "5"), "is empty"),
    (("--n", "7"), "cannot reach 7"),
])
def test_main_refuses_a_bad_range(tmp_path, capsys, extra, fragment):
    files, out = make_files(tmp_path), tmp_path / "out.jsonl"
    refuses(capsys, tmp_path, argv_for(files, out, *extra), fragment=fragment)
    assert not out.exists()


def test_main_exit_code_is_1_when_a_system_produces_no_row(tmp_path):
    files, out = make_files(tmp_path), tmp_path / "out.jsonl"
    scorers = {"qwen3-0.6b": fake_scorer("qwen3-0.6b", fail_on=("Case sentence",)), "qwen3-1.7b": fake_scorer("qwen3-1.7b")}
    assert ft.main(argv_for(files, out), loader=loader_for(scorers), log=Recorder()) == 1
    assert {r["system"] for r in read_out(out)} == {"qwen3-1.7b"}              # the other system still ran


# ---- the script as a program ------------------------------------------------------------------

def test_help_names_the_output_file():
    done = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0
    assert "data/results/26_policy_llm/policy_firsttoken_results.jsonl" in " ".join(done.stdout.split())


def test_importing_the_script_does_not_import_torch():
    code = f"import sys; sys.path.insert(0, {str(ROOT)!r}); import policy_llm_firsttoken; print('torch' in sys.modules)"
    done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0 and done.stdout.strip() == "False"


def test_the_default_output_is_beside_the_other_policy_results_and_not_the_shared_file():
    assert ft.DEFAULT_OUT == CASE_DIR / "policy_firsttoken_results.jsonl"
    assert ft.DEFAULT_OUT != pr.DEFAULT_OUT
