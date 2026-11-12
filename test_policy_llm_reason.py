"""Tests for policy_llm_reason.py: the reason-first prompt, the Answer-line reading rule and the run loop
(`docs/policy_followup_plan.md`, task 1.1).

The models need torch and 1.4 to 3.8 GB of weights, so these tests use a fake model with the same interface.
"""
import hashlib
import inspect
import json
import subprocess
import sys
from pathlib import Path

import pytest

import policy_llm_reason as prs
import policy_llm_run as pr
import qwen_generate as qg

ROOT = Path(__file__).parent
SCRIPT = ROOT / "policy_llm_reason.py"
CASE_DIR = ROOT / "data" / "results" / "26_policy_llm"
LAST_LINE = "Answer with one word: full, partial or deny.\n"
TEMPLATE = "Rules.\n\n{case}\n\n" + LAST_LINE
REASON_TEMPLATE = prs.reason_template(TEMPLATE)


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


def make_files(tmp_path, rows=None, template=TEMPLATE, reason=None):
    """cases.jsonl, prompt.txt, a matching cases.meta.json and reason_prompt.txt (derived from the template)."""
    rows = case_rows() if rows is None else rows
    cases_b = "".join(json.dumps(r) + "\n" for r in rows).encode()
    cases, prompt, meta = tmp_path / "cases.jsonl", tmp_path / "prompt.txt", tmp_path / "cases.meta.json"
    reason_path = tmp_path / "reason_prompt.txt"
    cases.write_bytes(cases_b)
    prompt.write_bytes(template.encode())
    meta.write_text(json.dumps({"cases_sha256": hashlib.sha256(cases_b).hexdigest(),
                                "prompt_sha256": hashlib.sha256(template.encode()).hexdigest()}))
    reason_path.write_text(prs.reason_template(template) if reason is None else reason, encoding="utf-8")
    return cases, prompt, meta, reason_path


def argv_for(files, out, *extra):
    cases, prompt, meta, reason = files
    return ["--cases", str(cases), "--prompt", str(prompt), "--meta", str(meta), "--reason-prompt", str(reason),
            "--out", str(out), *extra]


def fake_model(system="qwen3-0.6b", replies=None, default="Rule R1 applies.\nAnswer: full", fail_on=(), tokens=12, hit=False):
    """generate() answers replies[key found in the prompt] or `default`; a poisoned word in the prompt raises."""
    seen = []

    def generate(prompt):
        seen.append(prompt)
        for word in fail_on:
            if word in prompt:
                raise RuntimeError(f"boom on {word}")
        text = default
        for key, value in (replies or {}).items():
            if key in prompt:
                text = value
        return qg.Generation(text, tokens, hit)

    model = qg.Model(system=system, model_id=qg.SYSTEMS[system], generate=generate, label="fake")
    generate.seen = seen
    return model


def read_out(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# ---- the reading rule: the word after the last `Answer:` --------------------------------------

@pytest.mark.parametrize("reply, expected", [
    ("Rule R5 applies.\nAnswer: deny", "deny"),
    ("Rule R5 applies.\nAnswer: **deny**", "deny"),                      # markdown asterisks are ignored
    ("Rule R5 applies.\n**Answer: deny**", "deny"),
    ("Rule R5 applies.\n**Answer:** deny", "deny"),
    ("Rule R4 applies.\nAnswer: Partial.", "partial"),                   # lowercased, punctuation after the word dropped
    ("Rule R4 applies.\nAnswer:\npartial", "partial"),                   # the word may start the next line
    ("Rule R2: the flexible fare is refunded in full.\nAnswer: partial", "partial"),   # `full` in the reasoning is not read
    ("Answer: full. No, the rule gives half.\nAnswer: partial", "partial"),            # the last Answer line counts
    ("Final Answer: full", "full"),
])
def test_parse_answer_line_reads_the_word_after_the_last_answer(reply, expected):
    assert prs.parse_answer_line(reply) == expected


@pytest.mark.parametrize("reply", [
    "",
    "Rule R4 applies, so the refund is partial.",                        # no Answer line at all
    "Rule R5 applies. The customer gets no refund. Therefore deny",       # an outcome word, but no Answer line
    "R4 applies; 2 to 13 days out means half, so",                       # cut before the Answer line
    "Rule R4 applies.\nAnswer:",                                         # nothing after the colon
    "Rule R4 applies.\nAnswer: **",                                      # only asterisks after it
    "Rule R4 applies.\nAnswer: half",                                    # a word that is not an outcome
    "Rule R4 applies.\nAnswer: the refund is partial",                   # the word after Answer: is `the`
    "Rule R4 applies.\nAnswer: denied",                                  # whole words only
    "Rule R4 applies.\nAnswer: partial\nAnswer:",                        # the last Answer line is empty
])
def test_parse_answer_line_is_none_without_an_outcome_after_the_last_answer(reply):
    assert prs.parse_answer_line(reply) is None


def test_the_first_word_reading_is_the_one_of_the_one_word_run():
    assert prs.parse_outcome is pr.parse_outcome
    reply = "Rule R2: refunded in full.\nAnswer: partial"
    assert (prs.parse_outcome(reply), prs.parse_answer_line(reply)) == ("full", "partial")


# ---- the prompt -------------------------------------------------------------------------------

def test_reason_template_replaces_only_the_last_line():
    out = prs.reason_template(TEMPLATE)
    assert out.startswith("Rules.\n\n{case}\n\n") and not out.startswith(TEMPLATE)
    assert out.splitlines()[-1] == prs.REASON_LINE and out.endswith("\n") and "one word" not in out
    assert prs.REASON_LINE == ("First name the rule that applies and check its condition against the case. "
                               "Then write the final line as: Answer: full, partial or deny.")


def test_reason_template_refuses_a_prompt_that_does_not_end_in_the_one_word_line():
    with pytest.raises(pr.UserError, match="last line"):
        prs.reason_template("Rules.\n\n{case}\n\nSay something.\n")


def test_the_saved_reason_prompt_is_the_saved_prompt_with_its_last_line_replaced():
    base = (CASE_DIR / "prompt.txt").read_text(encoding="utf-8")
    saved = (CASE_DIR / "reason_prompt.txt").read_text(encoding="utf-8")
    assert saved == prs.reason_template(base) and saved.count("{case}") == 1
    assert saved.splitlines()[:-1] == base.splitlines()[:-1]


def test_the_limit_is_256_new_tokens_and_the_systems_are_qwen_generates():
    assert prs.MAX_NEW_TOKENS == 256
    assert prs.SYSTEMS is qg.SYSTEMS


def test_the_loader_decodes_greedily_with_thinking_off_and_the_256_token_limit():
    src = inspect.getsource(prs.load_for_reason)
    for needle in ("do_sample=False", "temperature=None", "top_p=None", "top_k=None", "enable_thinking=False",
                   "max_new_tokens=MAX_NEW_TOKENS", "torch.float32"):
        assert needle in src, needle


def test_the_default_output_is_the_reason_results_file_and_help_names_it():
    assert prs.DEFAULT_OUT == CASE_DIR / "policy_reason_results.jsonl"
    proc = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0 and "policy_reason_results.jsonl" in " ".join(proc.stdout.split())


# ---- reading the files ------------------------------------------------------------------------

def test_read_reason_inputs_returns_both_templates_and_every_row(tmp_path):
    files = make_files(tmp_path)
    template, reason, rows = prs.read_reason_inputs(*files)
    assert template == TEMPLATE and reason == REASON_TEMPLATE and [r["id"] for r in rows] == list(range(6))


def test_read_reason_inputs_accepts_the_real_files():
    template, reason, rows = prs.read_reason_inputs(pr.DEFAULT_CASES, pr.DEFAULT_PROMPT, pr.DEFAULT_META, prs.DEFAULT_REASON_PROMPT)
    assert len(rows) == 300 and reason.count("{case}") == 1 and reason != template


LONG_FILES = ("long_cases.jsonl", "long_prompt.txt", "long_cases.meta.json", "long_reason_prompt.txt")


def test_the_saved_long_reason_prompt_is_the_long_prompt_with_its_last_line_replaced():
    """Task 2.3: the same change to `long_prompt.txt` (49 rules) as `reason_prompt.txt` makes to `prompt.txt`."""
    base = (CASE_DIR / "long_prompt.txt").read_text(encoding="utf-8")
    saved = (CASE_DIR / "long_reason_prompt.txt").read_text(encoding="utf-8")
    assert saved == prs.reason_template(base) and saved.count("{case}") == 1
    assert saved.splitlines()[:-1] == base.splitlines()[:-1] and saved.splitlines()[-1] == prs.REASON_LINE


def test_read_reason_inputs_accepts_the_real_long_files():
    template, reason, rows = prs.read_reason_inputs(*(CASE_DIR / name for name in LONG_FILES))
    assert len(rows) == 100 and reason.count("{case}") == 1 and reason != template and template.count("- G") == 49


def test_main_refuses_the_long_cases_resumed_into_the_five_rule_results(tmp_path, capsys):
    """Task 2.3 runs without `--out` by mistake: the rows of the five-rule study must not be extended with 49-rule rows."""
    out = tmp_path / "copy.jsonl"
    out.write_text("".join((CASE_DIR / "policy_reason_results.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)[:3]),
                   encoding="utf-8")
    before = out.read_text()
    loaded = []
    argv = ["--cases", str(CASE_DIR / LONG_FILES[0]), "--prompt", str(CASE_DIR / LONG_FILES[1]), "--meta", str(CASE_DIR / LONG_FILES[2]),
            "--reason-prompt", str(CASE_DIR / LONG_FILES[3]), "--out", str(out), "--resume", "--system", "qwen3-1.7b", "--end", "40"]
    assert prs.main(argv, loader=lambda a, s: loaded.append(s), log=Recorder()) == 1
    assert loaded == [] and out.read_text() == before and "different prompt" in capsys.readouterr().err


def test_read_reason_inputs_refuses_a_changed_prompt_txt(tmp_path):
    cases, prompt, meta, reason = make_files(tmp_path)
    prompt.write_text(TEMPLATE.replace("Rules.", "Other rules."))
    with pytest.raises(pr.UserError, match="SHA-256"):
        prs.read_reason_inputs(cases, prompt, meta, reason)


def test_read_reason_inputs_refuses_changed_cases(tmp_path):
    cases, prompt, meta, reason = make_files(tmp_path)
    cases.write_text(cases.read_text().replace('"full"', '"deny"', 1))
    with pytest.raises(pr.UserError, match="SHA-256"):
        prs.read_reason_inputs(cases, prompt, meta, reason)


def test_read_reason_inputs_refuses_a_reason_prompt_that_is_not_the_derived_one(tmp_path):
    files = make_files(tmp_path, reason=REASON_TEMPLATE.replace("First name", "Briefly name"))
    with pytest.raises(pr.UserError, match="reason_prompt.txt.*last line"):
        prs.read_reason_inputs(*files)


def test_read_reason_inputs_names_a_missing_reason_prompt(tmp_path):
    files = make_files(tmp_path)
    files[3].unlink()
    with pytest.raises(pr.UserError, match="reason prompt file not found"):
        prs.read_reason_inputs(*files)


# ---- the loop ---------------------------------------------------------------------------------

def test_run_cases_writes_a_flushed_record_and_a_log_line_per_case():
    sink, log = Recorder(), Recorder()
    res = prs.run_cases(fake_model(), REASON_TEMPLATE, case_rows(3), sink, log)
    assert [r["case_id"] for r in res.records] == [0, 1, 2]
    writes = [i for i, (k, _) in enumerate(sink.events) if k == "write"]
    assert len(writes) == 3 and all(sink.events[i + 1][0] == "flush" for i in writes)
    assert len(log.lines) == 3 and [i for i, (k, _) in enumerate(log.events) if k == "flush"]


def test_run_cases_record_has_the_fields_of_the_one_word_run_plus_first_word():
    res = prs.run_cases(fake_model(), REASON_TEMPLATE, case_rows(2), Recorder(), Recorder(), clock=iter([0.0, 1.5, 2.0, 5.0]).__next__)
    r0, r1 = res.records
    assert r0 == {"system": "qwen3-0.6b", "model": "Qwen/Qwen3-0.6B", "case_id": 0, "reply": "Rule R1 applies.\nAnswer: full",
                  "parsed": "full", "plain": "full", "correct": True, "new_tokens": 12, "hit_token_limit": False,
                  "seconds": 1.5, "prompt_sha256": pr.prompt_hash(pr.fill_prompt(REASON_TEMPLATE, "Case sentence 0.")),
                  "first_word": "full"}
    assert (r1["plain"], r1["parsed"], r1["correct"], r1["seconds"]) == ("deny", "full", False, 3.0)


def test_run_cases_sends_the_filled_reason_prompt_to_the_model():
    model = fake_model()
    prs.run_cases(model, REASON_TEMPLATE, case_rows(2), Recorder(), Recorder())
    assert model.generate.seen == [pr.fill_prompt(REASON_TEMPLATE, "Case sentence 0."), pr.fill_prompt(REASON_TEMPLATE, "Case sentence 1.")]
    assert all("First name the rule" in p for p in model.generate.seen)


def test_a_reply_with_answer_bold_deny_is_read_as_deny():
    model = fake_model(default="R5 applies: under 2 days out, the customer cancelled.\n**Answer: **deny**")
    res = prs.run_cases(model, REASON_TEMPLATE, case_rows(2)[1:], Recorder(), Recorder())
    assert (res.records[0]["parsed"], res.records[0]["correct"]) == ("deny", True)


def test_a_reply_that_names_full_in_its_reasoning_and_answers_partial_is_partial():
    reply = "R3 would give a full refund, but the booking is 5 days out, so R4 applies.\nAnswer: partial"
    rows = [dict(case_rows(1)[0], plain="partial")]
    res = prs.run_cases(fake_model(default=reply), REASON_TEMPLATE, rows, Recorder(), Recorder())
    r = res.records[0]
    assert (r["parsed"], r["first_word"], r["correct"]) == ("partial", "full", True)


def test_a_reply_with_no_answer_line_is_a_no_outcome_error_that_is_kept_and_counted():
    sink, log = Recorder(), Recorder()
    reply = "R4 applies: standard fare, 2 to 13 days out, so the refund is partial."
    res = prs.run_cases(fake_model(default=reply), REASON_TEMPLATE, case_rows(2), sink, log)
    assert len(res.records) == 2 and not res.skipped          # kept, not dropped
    r = res.records[0]
    assert (r["parsed"], r["correct"], r["first_word"], r["reply"]) == (None, False, "partial", reply)
    assert "WRONG (no outcome)" in log.lines[0]
    out = Recorder()
    prs.report("qwen3-0.6b", res.records, res.skipped, out)
    assert any(line.startswith("qwen3-0.6b: no outcome: 2") for line in out.lines)


def test_a_reply_cut_at_the_limit_is_recorded_and_counted_as_no_outcome():
    res = prs.run_cases(fake_model(default="Under rule R2 the flexible fare", tokens=256, hit=True), REASON_TEMPLATE,
                        case_rows(1), Recorder(), Recorder())
    r = res.records[0]
    assert (r["hit_token_limit"], r["new_tokens"], r["parsed"]) == (True, 256, None)
    out = Recorder()
    prs.report("qwen3-0.6b", res.records, res.skipped, out)
    assert any("cut at 256 tokens: 1" in line for line in out.lines)


def test_run_cases_cleans_a_think_block_before_reading_the_reply():
    res = prs.run_cases(fake_model(default="<think>\n\n</think>\n\nR1.\nAnswer: full"), REASON_TEMPLATE, case_rows(1), Recorder(), Recorder())
    assert (res.records[0]["reply"], res.records[0]["parsed"]) == ("R1.\nAnswer: full", "full")


def test_run_cases_logs_the_running_count_the_answer_and_the_no_outcome_count():
    log = Recorder()
    prs.run_cases(fake_model(), REASON_TEMPLATE, case_rows(3), Recorder(), log)
    assert log.lines[0].startswith("[1/3] qwen3-0.6b case 0 (days 20, standard, customer):")
    assert "answer full, plain full, right" in log.lines[0] and "1/1 right so far" in log.lines[0]
    assert "WRONG" in log.lines[1] and "1/2 right so far" in log.lines[1]
    assert "no outcome 0" in log.lines[2]


def test_run_cases_skips_a_case_that_raises_and_goes_on():
    sink, log = Recorder(), Recorder()
    res = prs.run_cases(fake_model(fail_on=["Case sentence 1."]), REASON_TEMPLATE, case_rows(3), sink, log)
    assert [r["case_id"] for r in res.records] == [0, 2] and [i for i, _ in res.skipped] == [1]
    assert any(line.startswith("SKIP qwen3-0.6b case 1: RuntimeError: boom") for line in log.lines)


def test_report_of_an_empty_run_does_not_divide_by_zero():
    out = Recorder()
    prs.report("qwen3-0.6b", [], [(3, "RuntimeError: x")], out)
    text = "\n".join(out.lines)
    assert "right: 0 of 0" in text and "median seconds per case: n/a" in text and "skipped: 1 (cases 3)" in text


# ---- main -------------------------------------------------------------------------------------

def run_main(tmp_path, *extra, model=None):
    files = make_files(tmp_path)
    out = tmp_path / "out.jsonl"
    log = Recorder()
    loaded = []

    def loader(args, system):
        loaded.append(system)
        return model or fake_model(system)

    code = prs.main(argv_for(files, out, *extra), loader=loader, log=log)
    return code, out, log, loaded


def test_main_runs_both_systems_smaller_first_and_writes_a_row_per_pair(tmp_path):
    code, out, log, loaded = run_main(tmp_path, "--n", "3")
    assert code == 0 and loaded == ["qwen3-0.6b", "qwen3-1.7b"]
    rows = read_out(out)
    assert [(r["system"], r["case_id"]) for r in rows] == [("qwen3-0.6b", i) for i in range(3)] + [("qwen3-1.7b", i) for i in range(3)]
    assert all("first_word" in r for r in rows) and any("machine:" in line for line in log.lines)


def test_main_sends_the_reason_prompt_not_the_one_word_prompt_and_stores_its_hash(tmp_path):
    model = fake_model()
    code, out, _, _ = run_main(tmp_path, "--n", "2", "--system", "qwen3-0.6b", model=model)
    assert code == 0 and len(model.generate.seen) == 2
    assert all("First name the rule" in p and "one word" not in p for p in model.generate.seen)
    assert [r["prompt_sha256"] for r in read_out(out)] == [pr.prompt_hash(p) for p in model.generate.seen]


def test_main_prints_the_machine_state_before_each_model_run(tmp_path):
    _, _, log, _ = run_main(tmp_path, "--n", "1")
    for system in qg.SYSTEMS:
        first_row = next(i for i, line in enumerate(log.lines) if line.startswith(f"[1/1] {system} "))
        before = [line for line in log.lines[:first_row] if line.startswith(f"{system}: machine before the run:")]
        assert before and "load average" in before[-1] and "swap" in before[-1], (system, before)


def test_main_with_one_system_loads_only_that_one(tmp_path):
    code, out, _, loaded = run_main(tmp_path, "--n", "2", "--system", "qwen3-1.7b")
    assert code == 0 and loaded == ["qwen3-1.7b"] and {r["system"] for r in read_out(out)} == {"qwen3-1.7b"}


def test_main_refuses_to_overwrite_an_existing_output_without_resume(tmp_path):
    files = make_files(tmp_path)
    out = tmp_path / "out.jsonl"
    out.write_text("{}\n")
    code = prs.main(argv_for(files, out), loader=lambda a, s: fake_model(s), log=Recorder())
    assert code == 1 and out.read_text() == "{}\n"


def test_main_resume_skips_pairs_already_done_and_appends_the_rest(tmp_path):
    files = make_files(tmp_path)
    out = tmp_path / "out.jsonl"
    assert prs.main(argv_for(files, out, "--n", "2"), loader=lambda a, s: fake_model(s), log=Recorder()) == 0
    first = read_out(out)
    model, log = fake_model(), Recorder()
    assert prs.main(argv_for(files, out, "--n", "4", "--resume"), loader=lambda a, s: model if s == "qwen3-0.6b" else fake_model(s), log=log) == 0
    rows = read_out(out)
    assert rows[:len(first)] == first
    assert sorted((r["system"], r["case_id"]) for r in rows) == sorted((s, i) for s in qg.SYSTEMS for i in range(4))
    assert len(model.generate.seen) == 2 and any("already done: 2; to do: 2" in line for line in log.lines)


def test_main_resume_with_nothing_left_loads_no_model(tmp_path):
    files = make_files(tmp_path)
    out = tmp_path / "out.jsonl"
    assert prs.main(argv_for(files, out, "--n", "2"), loader=lambda a, s: fake_model(s), log=Recorder()) == 0
    loaded, log = [], Recorder()
    assert prs.main(argv_for(files, out, "--n", "2", "--resume"), loader=lambda a, s: loaded.append(s), log=log) == 0
    assert loaded == [] and any("nothing to do" in line for line in log.lines)


def test_main_resume_refuses_rows_made_with_a_changed_reason_prompt(tmp_path, capsys):
    """The plan forbids choosing the prompt after seeing results: a resumed run with another wording stops."""
    files = make_files(tmp_path)
    out = tmp_path / "out.jsonl"
    assert prs.main(argv_for(files, out, "--n", "2"), loader=lambda a, s: fake_model(s), log=Recorder()) == 0
    before = out.read_text()
    # Another prompt.txt with its own meta file and a reason prompt derived from it, so every file check passes
    # and only the stored rows can object.
    second = tmp_path / "second"
    second.mkdir()
    files2 = make_files(second, template=TEMPLATE.replace("Rules.", "Other rules."))
    loaded = []
    code = prs.main(argv_for(files2, out, "--resume"), loader=lambda a, s: loaded.append(s), log=Recorder())
    assert code == 1 and loaded == [] and out.read_text() == before
    assert "different prompt" in capsys.readouterr().err


def test_main_resume_refuses_rows_made_with_the_one_word_prompt(tmp_path, capsys):
    """Rows of policy_llm_run.py (the one-word prompt) must not be taken for reason-first rows."""
    files = make_files(tmp_path)
    out = tmp_path / "out.jsonl"
    rows = case_rows(2)
    one_word = [{"system": "qwen3-0.6b", "model": "Qwen/Qwen3-0.6B", "case_id": r["id"], "reply": "full", "parsed": "full",
                 "plain": r["plain"], "correct": True, "new_tokens": 1, "hit_token_limit": False, "seconds": 1.0,
                 "prompt_sha256": pr.prompt_hash(pr.fill_prompt(TEMPLATE, r["case_text"]))} for r in rows]
    out.write_text("".join(json.dumps(r) + "\n" for r in one_word))
    loaded = []
    code = prs.main(argv_for(files, out, "--resume"), loader=lambda a, s: loaded.append(s), log=Recorder())
    assert code == 1 and loaded == [] and "different prompt" in capsys.readouterr().err


def test_main_resume_refuses_a_damaged_output_line(tmp_path, capsys):
    files = make_files(tmp_path)
    out = tmp_path / "out.jsonl"
    out.write_text("not json\n")
    code = prs.main(argv_for(files, out, "--resume"), loader=lambda a, s: fake_model(s), log=Recorder())
    assert code == 1 and "line 1" in capsys.readouterr().err


def test_main_rejects_end_and_n_together(tmp_path, capsys):
    code, out, _, loaded = run_main(tmp_path, "--end", "3", "--n", "2")
    assert code == 1 and loaded == [] and not out.exists() and "--end or --n" in capsys.readouterr().err


def test_main_rejects_a_range_past_the_last_case(tmp_path, capsys):
    code, out, _, loaded = run_main(tmp_path, "--start", "4", "--n", "5")
    assert code == 1 and loaded == [] and not out.exists() and "cannot reach 9" in capsys.readouterr().err


def test_main_stops_before_loading_a_model_when_prompt_txt_was_edited(tmp_path, capsys):
    files = make_files(tmp_path)
    files[1].write_text(TEMPLATE + "Be brief.\n")
    loaded = []
    code = prs.main(argv_for(files, tmp_path / "o.jsonl"), loader=lambda a, s: loaded.append(s), log=Recorder())
    assert code == 1 and loaded == [] and not (tmp_path / "o.jsonl").exists()
    assert "SHA-256 mismatch" in capsys.readouterr().err


def test_main_stops_before_loading_a_model_when_cases_were_edited(tmp_path, capsys):
    files = make_files(tmp_path)
    files[0].write_text(files[0].read_text().replace('"full"', '"deny"', 1))
    loaded = []
    code = prs.main(argv_for(files, tmp_path / "o.jsonl"), loader=lambda a, s: loaded.append(s), log=Recorder())
    assert code == 1 and loaded == [] and "SHA-256 mismatch" in capsys.readouterr().err


def test_main_stops_before_loading_a_model_when_the_reason_prompt_was_edited(tmp_path, capsys):
    files = make_files(tmp_path)
    files[3].write_text(REASON_TEMPLATE + "Be brief.\n")
    loaded = []
    code = prs.main(argv_for(files, tmp_path / "o.jsonl"), loader=lambda a, s: loaded.append(s), log=Recorder())
    assert code == 1 and loaded == [] and not (tmp_path / "o.jsonl").exists()
    assert "reason_prompt.txt" in capsys.readouterr().err


def test_main_exit_code_is_1_when_a_system_wrote_no_row(tmp_path):
    files = make_files(tmp_path)
    code = prs.main(argv_for(files, tmp_path / "o.jsonl", "--n", "2", "--system", "qwen3-0.6b"),
                    loader=lambda a, s: fake_model(s, fail_on=["Case sentence"]), log=Recorder())
    assert code == 1


# ---- the command line -------------------------------------------------------------------------

def test_the_script_fails_with_a_one_line_error_and_no_traceback_on_a_missing_cases_file(tmp_path):
    proc = subprocess.run([sys.executable, str(SCRIPT), "--cases", str(tmp_path / "none.jsonl"), "--out", str(tmp_path / "o.jsonl")],
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 1 and proc.stderr.startswith("error: cases file not found") and "Traceback" not in proc.stderr
    assert not (tmp_path / "o.jsonl").exists()


def test_the_script_imports_no_torch_at_the_top():
    proc = subprocess.run([sys.executable, "-c", "import sys, policy_llm_reason; print('torch' in sys.modules)"],
                          capture_output=True, text=True, cwd=ROOT, timeout=60)
    assert proc.stdout.strip() == "False"


def test_the_script_does_not_write_the_shared_one_word_results_file_by_default():
    # policy_llm_results.jsonl is appended to by the hosted-model process while the follow-up plan runs.
    assert prs.DEFAULT_OUT != pr.DEFAULT_OUT and prs.DEFAULT_OUT.name == "policy_reason_results.jsonl"
