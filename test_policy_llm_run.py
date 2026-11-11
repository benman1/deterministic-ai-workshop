"""Tests for policy_llm_run.py: Qwen3 answers to the 300 refund cases, one JSON line per (system, case).

The models need torch and 1.4 to 3.8 GB of weights, so these tests use a fake model with the same
interface. Loading the real models is checked by running the script (see the probe log in
data/results/26_policy_llm/).
"""
import hashlib
import inspect
import json
import subprocess
import sys
from pathlib import Path

import pytest

import policy_llm_run as pr
import qwen_generate as qg

ROOT = Path(__file__).parent
SCRIPT = ROOT / "policy_llm_run.py"
CASE_DIR = ROOT / "data" / "results" / "26_policy_llm"
TEMPLATE = "Rules.\n\n{case}\n\nAnswer with one word: full, partial or deny.\n"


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
    """Small cases in the shape policy_llm_cases.py writes. Even ids are full, odd ids are deny."""
    return [{"id": i, "days": 20 + i, "flex": False, "airline": False, "plain": "full" if i % 2 == 0 else "deny",
             "source": "generator", "case_text": f"Case sentence {i}."} for i in range(n)]


def make_files(tmp_path, rows=None, template=TEMPLATE):
    """cases.jsonl, prompt.txt and a cases.meta.json whose hashes match them."""
    rows = case_rows() if rows is None else rows
    cases_b = "".join(json.dumps(r) + "\n" for r in rows).encode()
    cases = tmp_path / "cases.jsonl"
    prompt = tmp_path / "prompt.txt"
    meta = tmp_path / "cases.meta.json"
    cases.write_bytes(cases_b)
    prompt.write_bytes(template.encode())
    meta.write_text(json.dumps({"cases_sha256": hashlib.sha256(cases_b).hexdigest(),
                                "prompt_sha256": hashlib.sha256(template.encode()).hexdigest()}))
    return cases, prompt, meta


def fake_model(system="qwen3-0.6b", replies=None, default="full", fail_on=(), tokens=1, hit=False):
    """generate() answers replies[case sentence] or `default`; a poisoned word in the prompt raises."""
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


def run_main(tmp_path, *extra, rows=None):
    cases, prompt, meta = make_files(tmp_path, rows)
    out = tmp_path / "out.jsonl"
    log = Recorder()
    loaded = []

    def loader(args, system):
        loaded.append(system)
        return fake_model(system)

    argv = ["--cases", str(cases), "--prompt", str(prompt), "--meta", str(meta), "--out", str(out), *extra]
    code = pr.main(argv, loader=loader, log=log)
    return code, out, log, loaded


def read_out(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# ---- how a reply is read ----------------------------------------------------------------------

@pytest.mark.parametrize("reply, expected", [
    ("full", "full"), ("Full", "full"), ("DENY", "deny"), ("deny.", "deny"), ("partial\n", "partial"),
    ("The refund is partial.", "partial"),
    ("I think partial or full", "partial"),             # the first of the words, not the best one
    ("deny, not full", "deny"),
    ("  \n full \n", "full"),
])
def test_parse_outcome_takes_the_first_outcome_word(reply, expected):
    assert pr.parse_outcome(reply) == expected


@pytest.mark.parametrize("reply", ["", "   ", "none", "half", "refund", "fully refunded", "denied", "partially",
                                   "full_refund", "unfull", "R2"])
def test_parse_outcome_is_none_without_an_outcome_word(reply):
    assert pr.parse_outcome(reply) is None


def test_parse_outcome_does_not_read_the_rule_names_as_outcomes():
    # The rule names say "half" and "none"; the plan counts only the three outcome words.
    assert pr.parse_outcome("R4 standard fare, 2 to 13 days out: half") is None


# ---- the prompt -------------------------------------------------------------------------------

def test_fill_prompt_puts_the_case_in_the_placeholder():
    assert pr.fill_prompt(TEMPLATE, "The customer cancelled.") == (
        "Rules.\n\nThe customer cancelled.\n\nAnswer with one word: full, partial or deny.\n")


def test_fill_prompt_is_the_same_replacement_as_the_case_builder():
    pc = pytest.importorskip("policy_llm_cases")
    text = (CASE_DIR / "prompt.txt").read_text()
    case = "The airline cancelled a standard fare booking 1 day before departure."
    assert pr.fill_prompt(text, case) == pc.fill_prompt(text, case)


def test_the_limit_is_32_new_tokens_and_the_systems_are_qwen_generates():
    assert pr.MAX_NEW_TOKENS == 32
    assert pr.SYSTEMS is qg.SYSTEMS


def test_the_loader_decodes_greedily_with_thinking_off_and_the_32_token_limit():
    # The real loader needs torch and the weights, so its decoding settings are checked in the source;
    # the probe log in data/results/26_policy_llm/ shows them in use.
    src = inspect.getsource(pr.load_for_policy)
    for needle in ("do_sample=False", "temperature=None", "top_p=None", "top_k=None", "enable_thinking=False",
                   "max_new_tokens=MAX_NEW_TOKENS", "torch.float32"):
        assert needle in src, needle
    assert "build_user_message" not in src          # the prompt is the whole user turn, not an article plus an instruction


def test_the_summary_script_is_not_edited_for_this_study():
    # test_ncm_faithfulness_summary.py compares qwen_generate.py with the commit its committed results name.
    assert not hasattr(pr, "load_qwen") and "policy_llm_run" not in Path(qg.__file__).read_text(encoding="utf-8")


# ---- reading the case files -------------------------------------------------------------------

def test_read_cases_returns_the_template_and_every_row(tmp_path):
    cases, prompt, meta = make_files(tmp_path)
    template, rows = pr.read_cases(cases, prompt, meta)
    assert template == TEMPLATE
    assert [r["id"] for r in rows] == list(range(6))
    assert rows[1]["plain"] == "deny"


def test_read_cases_accepts_the_real_files():
    template, rows = pr.read_cases(pr.DEFAULT_CASES, pr.DEFAULT_PROMPT, pr.DEFAULT_META)
    assert len(rows) == 300 and template.count("{case}") == 1
    assert {r["plain"] for r in rows} == set(pr.OUTCOMES)


def test_read_cases_refuses_a_prompt_that_no_longer_matches_its_hash(tmp_path):
    cases, prompt, meta = make_files(tmp_path)
    prompt.write_text(TEMPLATE.replace("one word", "two words"))
    with pytest.raises(pr.UserError) as e:
        pr.read_cases(cases, prompt, meta)
    assert "prompt.txt" in str(e.value) and "SHA-256" in str(e.value)


def test_the_hash_mismatch_error_names_the_builder_of_either_case_set(tmp_path):
    """The long-policy cases (task 3.3) come from policy_llm_long.py, so a hint naming only policy_llm_cases.py misleads."""
    cases, prompt, meta = make_files(tmp_path)
    prompt.write_text(TEMPLATE.replace("one word", "two words"))
    with pytest.raises(pr.UserError) as e:
        pr.read_cases(cases, prompt, meta)
    assert "policy_llm_cases.py --check" in str(e.value) and "policy_llm_long.py --check" in str(e.value)


def test_read_cases_refuses_cases_that_no_longer_match_their_hash(tmp_path):
    cases, prompt, meta = make_files(tmp_path)
    cases.write_text(cases.read_text().replace('"full"', '"deny"', 1))
    with pytest.raises(pr.UserError) as e:
        pr.read_cases(cases, prompt, meta)
    assert "cases.jsonl" in str(e.value) and "SHA-256" in str(e.value)


@pytest.mark.parametrize("which", ["cases", "prompt", "meta"])
def test_read_cases_names_a_missing_file(tmp_path, which):
    files = dict(zip(("cases", "prompt", "meta"), make_files(tmp_path)))
    files[which].unlink()
    with pytest.raises(pr.UserError) as e:
        pr.read_cases(files["cases"], files["prompt"], files["meta"])
    assert "not found" in str(e.value)


def test_read_cases_refuses_a_meta_file_without_hashes(tmp_path):
    cases, prompt, meta = make_files(tmp_path)
    meta.write_text("{}")
    with pytest.raises(pr.UserError, match="cases_sha256"):
        pr.read_cases(cases, prompt, meta)


@pytest.mark.parametrize("template", ["No placeholder.\n", "{case} and {case}\n"])
def test_read_cases_wants_the_placeholder_exactly_once(tmp_path, template):
    cases, prompt, meta = make_files(tmp_path, template=template)
    with pytest.raises(pr.UserError, match="exactly once"):
        pr.read_cases(cases, prompt, meta)


def test_read_cases_names_the_line_of_a_bad_row(tmp_path):
    rows = case_rows(3)
    rows[2]["plain"] = "refund"
    cases, prompt, meta = make_files(tmp_path, rows)
    with pytest.raises(pr.UserError, match="line 3"):
        pr.read_cases(cases, prompt, meta)


def long_case_rows(n=3):
    """Cases of the 49-rule policy (task 3.3): facts the five-rule cases do not have, and no `airline`."""
    return [{"id": i, "fare": 1, "days": 5 + i, "flex": False, "loyalty": 0, "channel": 1, "region": 2, "amount": 100,
             "plain": "full", "rule": "G1.1.0", "source": "rule-cell",
             "case_text": f"The case: fare class 1, {5 + i} days before departure."} for i in range(n)]


def test_read_cases_accepts_cases_of_another_policy_that_have_no_airline_fact(tmp_path):
    cases, prompt, meta = make_files(tmp_path, long_case_rows())
    template, rows = pr.read_cases(cases, prompt, meta)
    assert [r["id"] for r in rows] == [0, 1, 2] and template == TEMPLATE


def test_read_cases_still_wants_a_case_sentence(tmp_path):
    rows = long_case_rows(2)
    del rows[1]["case_text"]
    cases, prompt, meta = make_files(tmp_path, rows)
    with pytest.raises(pr.UserError, match="line 2"):
        pr.read_cases(cases, prompt, meta)


def test_read_cases_refuses_ids_out_of_order(tmp_path):
    rows = case_rows(3)
    rows[1]["id"] = 5
    cases, prompt, meta = make_files(tmp_path, rows)
    with pytest.raises(pr.UserError, match="line 2"):
        pr.read_cases(cases, prompt, meta)


def test_read_cases_refuses_an_empty_file(tmp_path):
    cases, prompt, meta = make_files(tmp_path, rows=[])
    with pytest.raises(pr.UserError, match="no cases"):
        pr.read_cases(cases, prompt, meta)


@pytest.mark.parametrize("start, end, ids", [(0, None, [0, 1, 2, 3, 4, 5]), (2, 4, [2, 3]), (5, 6, [5])])
def test_select_cases_returns_the_range(start, end, ids):
    assert [r["id"] for r in pr.select_cases(case_rows(), start, end)] == ids


@pytest.mark.parametrize("start, end", [(3, 3), (4, 2), (-1, 3), (0, 7)])
def test_select_cases_refuses_an_empty_negative_or_too_long_range(start, end):
    with pytest.raises(pr.UserError):
        pr.select_cases(case_rows(), start, end)


# ---- the loop ---------------------------------------------------------------------------------

def test_run_cases_writes_a_flushed_record_and_a_log_line_per_case():
    sink, log = Recorder(), Recorder()
    res = pr.run_cases(fake_model(), TEMPLATE, case_rows(3), sink, log)
    assert [r["case_id"] for r in res.records] == [0, 1, 2]
    writes = [i for i, (k, _) in enumerate(sink.events) if k == "write"]
    assert len(writes) == 3 and all(sink.events[i + 1][0] == "flush" for i in writes)
    assert len(log.lines) == 3
    assert [i for i, (k, _) in enumerate(log.events) if k == "flush"], "the log is flushed as it is written"


def test_run_cases_record_fields_and_correctness():
    sink, log = Recorder(), Recorder()
    res = pr.run_cases(fake_model(default="full"), TEMPLATE, case_rows(2), sink, log, clock=iter([0.0, 1.5, 2.0, 5.0]).__next__)
    r0, r1 = res.records
    assert r0 == {"system": "qwen3-0.6b", "model": "Qwen/Qwen3-0.6B", "case_id": 0, "reply": "full", "parsed": "full",
                  "plain": "full", "correct": True, "new_tokens": 1, "hit_token_limit": False, "seconds": 1.5,
                  "prompt_sha256": pr.prompt_hash(pr.fill_prompt(TEMPLATE, "Case sentence 0."))}
    assert (r1["plain"], r1["parsed"], r1["correct"], r1["seconds"]) == ("deny", "full", False, 3.0)


def test_run_cases_sends_the_filled_prompt_to_the_model_unchanged():
    model = fake_model()
    pr.run_cases(model, TEMPLATE, case_rows(2), Recorder(), Recorder())
    assert model.generate.seen == [pr.fill_prompt(TEMPLATE, "Case sentence 0."), pr.fill_prompt(TEMPLATE, "Case sentence 1.")]


def test_run_cases_counts_a_reply_without_an_outcome_word_as_wrong_and_keeps_the_reply():
    sink, log = Recorder(), Recorder()
    res = pr.run_cases(fake_model(default="I am not sure."), TEMPLATE, case_rows(1), sink, log)
    r = res.records[0]
    assert (r["reply"], r["parsed"], r["correct"]) == ("I am not sure.", None, False)
    assert "WRONG (no outcome)" in log.lines[0] and "I am not sure." in log.lines[0]


def test_run_cases_cleans_a_think_block_before_reading_the_reply():
    res = pr.run_cases(fake_model(default="<think>\n\n</think>\n\nPartial"), TEMPLATE, case_rows(1), Recorder(), Recorder())
    assert (res.records[0]["reply"], res.records[0]["parsed"]) == ("Partial", "partial")


def test_run_cases_records_a_reply_cut_at_the_limit():
    res = pr.run_cases(fake_model(default="Under rule R2 the", tokens=32, hit=True), TEMPLATE, case_rows(1), Recorder(), Recorder())
    assert res.records[0]["hit_token_limit"] is True and res.records[0]["new_tokens"] == 32


def test_run_cases_logs_the_running_count_and_the_reply_as_it_goes():
    log = Recorder()
    pr.run_cases(fake_model(default="full"), TEMPLATE, case_rows(4), Recorder(), log)
    assert "1/1 right so far" in log.lines[0] and "reply 'full' -> full, plain full, right" in log.lines[0]
    assert "WRONG" in log.lines[1] and "1/2 right so far" in log.lines[1]
    assert log.lines[3].startswith("[4/4] qwen3-0.6b case 3")


def test_run_cases_logs_the_facts_of_a_five_rule_case_as_days_fare_and_who_cancelled():
    log = Recorder()
    pr.run_cases(fake_model(), TEMPLATE, case_rows(1), Recorder(), log)
    assert "case 0 (days 20, standard, customer):" in log.lines[0]


def test_run_cases_logs_the_case_sentence_for_cases_that_have_no_airline_fact():
    sink, log = Recorder(), Recorder()
    res = pr.run_cases(fake_model(), TEMPLATE, long_case_rows(2), sink, log)
    assert [r["case_id"] for r in res.records] == [0, 1] and not res.skipped
    assert "case 0 (The case: fare class 1, 5 days before departure.):" in log.lines[0]


def test_run_cases_skips_a_case_that_raises_and_goes_on():
    sink, log = Recorder(), Recorder()
    res = pr.run_cases(fake_model(fail_on=["Case sentence 1."]), TEMPLATE, case_rows(3), sink, log)
    assert [r["case_id"] for r in res.records] == [0, 2]
    assert [i for i, _ in res.skipped] == [1]
    assert any(line.startswith("SKIP qwen3-0.6b case 1: RuntimeError: boom") for line in log.lines)


def test_report_gives_counts_median_and_the_first_wrong_replies():
    sink, log = Recorder(), Recorder()
    res = pr.run_cases(fake_model(default="full"), TEMPLATE, case_rows(4), sink, log)
    out = Recorder()
    pr.report("qwen3-0.6b", res.records, res.skipped, out)
    text = "\n".join(out.lines)
    assert "right: 2 of 4 (50.0%)" in text and "no outcome in the reply: 0" in text
    assert "cut at 32 tokens: 0" in text and "median seconds per case:" in text
    assert "case 1: 'full' -> full, plain deny" in text and "skipped: 0" in text


def test_report_of_an_empty_run_does_not_divide_by_zero():
    out = Recorder()
    pr.report("qwen3-0.6b", [], [(3, "RuntimeError: x")], out)
    text = "\n".join(out.lines)
    assert "right: 0 of 0" in text and "median seconds per case: n/a" in text and "skipped: 1 (cases 3)" in text


# ---- main -------------------------------------------------------------------------------------

def test_main_runs_both_systems_smaller_first_and_writes_a_row_per_pair(tmp_path):
    code, out, log, loaded = run_main(tmp_path, "--n", "3")
    assert code == 0 and loaded == ["qwen3-0.6b", "qwen3-1.7b"]
    rows = read_out(out)
    assert [(r["system"], r["case_id"]) for r in rows] == [("qwen3-0.6b", i) for i in range(3)] + [("qwen3-1.7b", i) for i in range(3)]
    assert any("machine:" in line for line in log.lines)


def test_main_with_one_system_loads_only_that_one(tmp_path):
    code, out, _, loaded = run_main(tmp_path, "--n", "2", "--system", "qwen3-1.7b")
    assert code == 0 and loaded == ["qwen3-1.7b"]
    assert {r["system"] for r in read_out(out)} == {"qwen3-1.7b"}


def test_main_refuses_to_overwrite_an_existing_output_without_resume(tmp_path):
    cases, prompt, meta = make_files(tmp_path)
    out = tmp_path / "out.jsonl"
    out.write_text("{}\n")
    code = pr.main(["--cases", str(cases), "--prompt", str(prompt), "--meta", str(meta), "--out", str(out)],
                   loader=lambda a, s: fake_model(s), log=Recorder())
    assert code == 1 and out.read_text() == "{}\n"


def test_main_resume_skips_pairs_already_done_and_appends_the_rest(tmp_path):
    cases, prompt, meta = make_files(tmp_path)
    out = tmp_path / "out.jsonl"
    base = ["--cases", str(cases), "--prompt", str(prompt), "--meta", str(meta), "--out", str(out)]
    assert pr.main([*base, "--n", "2"], loader=lambda a, s: fake_model(s), log=Recorder()) == 0
    first = read_out(out)
    model = fake_model()
    log = Recorder()
    assert pr.main([*base, "--n", "4", "--resume"], loader=lambda a, s: model if s == "qwen3-0.6b" else fake_model(s), log=log) == 0
    rows = read_out(out)
    assert rows[:len(first)] == first
    assert sorted((r["system"], r["case_id"]) for r in rows) == sorted((s, i) for s in qg.SYSTEMS for i in range(4))
    assert len(model.generate.seen) == 2       # cases 2 and 3 only
    assert any("already done: 2; to do: 2" in line for line in log.lines)


def test_main_resume_with_nothing_left_loads_no_model(tmp_path):
    cases, prompt, meta = make_files(tmp_path)
    out = tmp_path / "out.jsonl"
    base = ["--cases", str(cases), "--prompt", str(prompt), "--meta", str(meta), "--out", str(out), "--n", "2"]
    assert pr.main(base, loader=lambda a, s: fake_model(s), log=Recorder()) == 0
    loaded = []
    log = Recorder()
    assert pr.main([*base, "--resume"], loader=lambda a, s: loaded.append(s), log=log) == 0
    assert loaded == [] and any("nothing to do" in line for line in log.lines)


def test_main_resume_refuses_rows_made_with_a_different_prompt(tmp_path, capsys):
    cases, prompt, meta = make_files(tmp_path)
    out = tmp_path / "out.jsonl"
    base = ["--cases", str(cases), "--prompt", str(prompt), "--meta", str(meta), "--out", str(out)]
    assert pr.main([*base, "--n", "2"], loader=lambda a, s: fake_model(s), log=Recorder()) == 0
    before = out.read_text()
    # A second prompt, with its own meta file so the hash check passes: only the stored rows can object.
    other = TEMPLATE.replace("Rules.", "Other rules.")
    second = tmp_path / "second"
    second.mkdir()
    cases2, prompt2, meta2 = make_files(second, template=other)
    loaded = []
    code = pr.main(["--cases", str(cases2), "--prompt", str(prompt2), "--meta", str(meta2), "--out", str(out), "--resume"],
                   loader=lambda a, s: loaded.append(s), log=Recorder())
    assert code == 1 and loaded == [] and out.read_text() == before
    assert "different prompt" in capsys.readouterr().err


def test_main_resume_refuses_a_damaged_output_line(tmp_path, capsys):
    cases, prompt, meta = make_files(tmp_path)
    out = tmp_path / "out.jsonl"
    out.write_text("not json\n")
    code = pr.main(["--cases", str(cases), "--prompt", str(prompt), "--meta", str(meta), "--out", str(out), "--resume"],
                   loader=lambda a, s: fake_model(s), log=Recorder())
    assert code == 1 and "line 1" in capsys.readouterr().err


def test_main_rejects_end_and_n_together(tmp_path, capsys):
    code, out, _, loaded = run_main(tmp_path, "--end", "3", "--n", "2")
    assert code == 1 and loaded == [] and not out.exists()
    assert "--end or --n" in capsys.readouterr().err


def test_main_rejects_a_range_past_the_last_case(tmp_path, capsys):
    code, out, _, loaded = run_main(tmp_path, "--start", "4", "--n", "5")
    assert code == 1 and loaded == [] and not out.exists()
    assert "cannot reach 9" in capsys.readouterr().err


def test_main_stops_before_loading_a_model_when_the_prompt_was_edited(tmp_path, capsys):
    cases, prompt, meta = make_files(tmp_path)
    prompt.write_text(TEMPLATE + "Be brief.\n")
    loaded = []
    code = pr.main(["--cases", str(cases), "--prompt", str(prompt), "--meta", str(meta), "--out", str(tmp_path / "o.jsonl")],
                   loader=lambda a, s: loaded.append(s), log=Recorder())
    assert code == 1 and loaded == [] and not (tmp_path / "o.jsonl").exists()
    assert "SHA-256 mismatch" in capsys.readouterr().err


def test_main_exit_code_is_1_when_a_system_wrote_no_row(tmp_path):
    def loader(args, system):
        return fake_model(system, fail_on=["Case sentence"])
    cases, prompt, meta = make_files(tmp_path)
    code = pr.main(["--cases", str(cases), "--prompt", str(prompt), "--meta", str(meta), "--out", str(tmp_path / "o.jsonl"),
                    "--n", "2", "--system", "qwen3-0.6b"], loader=loader, log=Recorder())
    assert code == 1


# ---- the command line -------------------------------------------------------------------------

def test_the_script_fails_with_a_one_line_error_and_no_traceback_on_a_missing_cases_file(tmp_path):
    proc = subprocess.run([sys.executable, str(SCRIPT), "--cases", str(tmp_path / "none.jsonl"), "--out", str(tmp_path / "o.jsonl")],
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 1
    assert proc.stderr.startswith("error: cases file not found") and "Traceback" not in proc.stderr
    assert not (tmp_path / "o.jsonl").exists()


def test_the_script_imports_no_torch_at_the_top():
    proc = subprocess.run([sys.executable, "-c", "import sys, policy_llm_run; print('torch' in sys.modules)"],
                          capture_output=True, text=True, cwd=ROOT, timeout=60)
    assert proc.stdout.strip() == "False"
