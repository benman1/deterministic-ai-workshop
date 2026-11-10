"""Tests for qwen_generate.py: Qwen3 summaries of the articles NCM read, one JSON line per (system, document).

The models need torch and 1.4 to 3.8 GB of weights, so these tests use a fake model with the same
interface. Loading the real models is checked by running the script (see docs/ncm_faithfulness_notes.md).
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

import qwen_generate as qg

ROOT = Path(__file__).parent
SCRIPT = ROOT / "qwen_generate.py"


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


def article_rows(n=5, first=0):
    """What ncm_generate.py wrote: only `index` and `article` matter to this script."""
    return [{"index": first + k, "article": f"Article number {first + k}.", "summary": "ncm", "seconds": 1.0}
            for k in range(n)]


def fake_model(system="qwen3-0.6b", fail_on=(), reply=None, tokens=7, hit=False):
    """generate() answers 'summary of <article>' unless the article holds a poisoned word."""
    seen = []

    def generate(article):
        seen.append(article)
        for word in fail_on:
            if word in article:
                raise RuntimeError(f"boom on {word}")
        text = reply if reply is not None else f"summary of {article}"
        return qg.Generation(text, tokens, hit)

    model = qg.Model(system=system, model_id=qg.SYSTEMS[system], generate=generate, label="fake")
    generate.seen = seen          # a NamedTuple takes no new attributes; the call log lives on the function
    return model


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


# ---- prompt and cleaning ----------------------------------------------------------------------

def test_the_prompt_is_the_one_in_the_plan_and_follows_the_article():
    msg = qg.build_user_message("The article text.")
    assert qg.PROMPT == "Summarize the article in one sentence."
    assert msg == "The article text.\n\nSummarize the article in one sentence."


def test_the_limit_and_the_systems_are_the_ones_in_the_plan():
    assert qg.MAX_NEW_TOKENS == 48
    assert qg.SYSTEMS == {"qwen3-0.6b": "Qwen/Qwen3-0.6B", "qwen3-1.7b": "Qwen/Qwen3-1.7B"}


def test_clean_summary_strips_white_space_and_keeps_ordinary_text():
    assert qg.clean_summary("  A sentence.\n") == "A sentence."
    assert qg.clean_summary("") == ""


def test_clean_summary_removes_a_thinking_block_that_slipped_through():
    assert qg.clean_summary("<think>\n\n</think>\n\nThe answer.") == "The answer."
    assert qg.clean_summary("<think>some long reasoning</think> The answer.") == "The answer."


def test_clean_summary_of_an_unfinished_thinking_block_is_empty_not_the_reasoning():
    assert qg.clean_summary("<think>I will start by reading") == ""


# ---- reading the articles ---------------------------------------------------------------------

def test_read_articles_returns_the_range_in_index_order(tmp_path):
    p = write_jsonl(tmp_path / "ncm.jsonl", article_rows(6)[::-1])     # file order does not matter
    rows = qg.read_articles(p, 1, 4)
    assert [r["index"] for r in rows] == [1, 2, 3]
    assert rows[0]["article"] == "Article number 1."


def test_read_articles_without_an_end_reads_to_the_last_document(tmp_path):
    p = write_jsonl(tmp_path / "ncm.jsonl", article_rows(4))
    assert [r["index"] for r in qg.read_articles(p, 2, None)] == [2, 3]


def test_read_articles_names_the_documents_the_file_does_not_hold(tmp_path):
    p = write_jsonl(tmp_path / "ncm.jsonl", article_rows(3))
    with pytest.raises(qg.UserError) as e:
        qg.read_articles(p, 0, 6)
    assert "3, 4, 5" in str(e.value) and "ncm_generate.py" in str(e.value)


def test_read_articles_skips_a_gap_in_the_file_only_by_refusing(tmp_path):
    p = write_jsonl(tmp_path / "ncm.jsonl", [r for r in article_rows(4) if r["index"] != 2])
    with pytest.raises(qg.UserError) as e:
        qg.read_articles(p, 0, 4)
    assert "2" in str(e.value)


@pytest.mark.parametrize("start, end", [(5, 5), (7, 3), (-1, 2)])
def test_read_articles_rejects_an_empty_or_negative_range(tmp_path, start, end):
    p = write_jsonl(tmp_path / "ncm.jsonl", article_rows(4))
    with pytest.raises(qg.UserError):
        qg.read_articles(p, start, end)


def test_read_articles_names_the_line_of_a_damaged_record(tmp_path):
    p = tmp_path / "ncm.jsonl"
    p.write_text(json.dumps(article_rows(1)[0]) + "\nnot json\n", encoding="utf-8")
    with pytest.raises(qg.UserError) as e:
        qg.read_articles(p, 0, 1)
    assert "line 2" in str(e.value)


@pytest.mark.parametrize("bad", [{"index": 0}, {"article": "x"}, {"index": "zero", "article": "x"},
                                 {"index": 0, "article": 12}])
def test_read_articles_refuses_a_row_without_an_index_and_article_text(tmp_path, bad):
    p = write_jsonl(tmp_path / "ncm.jsonl", [bad])
    with pytest.raises(qg.UserError) as e:
        qg.read_articles(p, 0, 1)
    assert "line 1" in str(e.value)


def test_read_articles_refuses_two_rows_for_one_document(tmp_path):
    p = write_jsonl(tmp_path / "ncm.jsonl", article_rows(2) + article_rows(1))
    with pytest.raises(qg.UserError) as e:
        qg.read_articles(p, 0, 2)
    assert "twice" in str(e.value)


def test_read_articles_missing_file_names_the_path_and_the_script_that_makes_it(tmp_path):
    with pytest.raises(qg.UserError) as e:
        qg.read_articles(tmp_path / "none.jsonl", 0, 1)
    assert str(tmp_path / "none.jsonl") in str(e.value) and "ncm_generate.py" in str(e.value)


def test_quiet_tokenizers_stops_the_fork_warning_but_respects_a_choice_already_made(monkeypatch):
    """machine_state() runs `sysctl` after the tokenizer has been used; without this, stderr gets a fork warning."""
    monkeypatch.delenv("TOKENIZERS_PARALLELISM", raising=False)
    qg.quiet_tokenizers()
    assert qg.os.environ["TOKENIZERS_PARALLELISM"] == "false"
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "true")
    qg.quiet_tokenizers()
    assert qg.os.environ["TOKENIZERS_PARALLELISM"] == "true"


# ---- the loop ---------------------------------------------------------------------------------

def test_loop_writes_one_json_line_and_one_log_line_per_document(tmp_path):
    out, log = tmp_path / "q.jsonl", Recorder()
    rows = article_rows(3)
    with out.open("w") as sink:
        res = qg.generate_documents(fake_model(), rows, sink, log)
    written = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["index"] for r in written] == [0, 1, 2]
    assert all(r["system"] == "qwen3-0.6b" and r["model"] == "Qwen/Qwen3-0.6B" for r in written)
    assert written[1]["summary"] == "summary of Article number 1."
    assert len(res.records) == 3 and res.skipped == []
    doc_lines = [ln for ln in log.lines if ln.startswith("[")]
    assert len(doc_lines) == 3 and "qwen3-0.6b" in doc_lines[0] and "doc 0" in doc_lines[0]


def test_every_record_carries_the_fields_the_scorer_and_the_report_need(tmp_path):
    ticks = iter([10.0, 12.5])
    with (tmp_path / "q.jsonl").open("w") as sink:
        res = qg.generate_documents(fake_model(tokens=11), article_rows(1), sink, Recorder(), clock=lambda: next(ticks))
    r = res.records[0]
    assert set(r) == {"system", "model", "index", "summary", "summary_tokens", "hit_token_limit", "seconds",
                      "article_sha256"}
    assert r["seconds"] == 2.5 and r["summary_tokens"] == 11 and r["hit_token_limit"] is False
    assert r["article_sha256"] == hashlib.sha256(b"Article number 0.").hexdigest()[:16]


def test_the_model_reads_exactly_the_article_text_from_the_ncm_file(tmp_path):
    model, rows = fake_model(), article_rows(3)
    with (tmp_path / "q.jsonl").open("w") as sink:
        qg.generate_documents(model, rows, sink, Recorder())
    assert model.generate.seen == [r["article"] for r in rows]


def test_every_log_line_is_flushed_before_the_next_one(tmp_path):
    log = Recorder()
    with (tmp_path / "q.jsonl").open("w") as sink:
        qg.generate_documents(fake_model(), article_rows(3), sink, log)
    for i, (kind, _) in enumerate(log.events):
        if kind == "write":
            assert log.events[i + 1][0] == "flush", f"write at event {i} is not followed by a flush"


def test_the_jsonl_file_is_complete_after_each_document(tmp_path):
    """A killed run must lose at most the document in progress."""
    seen = []
    path = tmp_path / "q.jsonl"

    def generate(article):
        seen.append(len(path.read_text().splitlines()))
        return qg.Generation("x", 1, False)

    model = qg.Model("qwen3-0.6b", "Qwen/Qwen3-0.6B", generate, "fake")
    with path.open("w") as sink:
        qg.generate_documents(model, article_rows(3), sink, Recorder())
    assert seen == [0, 1, 2]


def test_a_failing_document_is_logged_with_its_index_and_skipped(tmp_path):
    out, log = tmp_path / "q.jsonl", Recorder()
    with out.open("w") as sink:
        res = qg.generate_documents(fake_model(fail_on=["number 2"]), article_rows(4), sink, log)
    assert [r["index"] for r in res.records] == [0, 1, 3]
    assert [i for i, _ in res.skipped] == [2]
    assert any(ln.startswith("SKIP qwen3-0.6b doc 2") and "boom on number 2" in ln for ln in log.lines)
    assert len(out.read_text().splitlines()) == 3


def test_an_empty_article_is_skipped_not_summarized(tmp_path):
    rows = article_rows(2)
    rows[1]["article"] = "  \n"
    model = fake_model()
    with (tmp_path / "q.jsonl").open("w") as sink:
        res = qg.generate_documents(model, rows, sink, Recorder())
    assert [r["index"] for r in res.records] == [0] and [i for i, _ in res.skipped] == [1]
    assert "empty" in res.skipped[0][1] and len(model.generate.seen) == 1


def test_an_empty_summary_is_written_not_skipped(tmp_path):
    with (tmp_path / "q.jsonl").open("w") as sink:
        res = qg.generate_documents(fake_model(reply=""), article_rows(1), sink, Recorder())
    assert res.records[0]["summary"] == "" and res.skipped == []


def test_the_summary_is_cleaned_before_it_is_written(tmp_path):
    with (tmp_path / "q.jsonl").open("w") as sink:
        res = qg.generate_documents(fake_model(reply="<think>\n\n</think>\n\n The answer. \n"), article_rows(1), sink,
                                    Recorder())
    assert res.records[0]["summary"] == "The answer."


def test_a_summary_cut_at_the_token_limit_is_marked_in_the_record_and_the_log(tmp_path):
    log = Recorder()
    with (tmp_path / "q.jsonl").open("w") as sink:
        res = qg.generate_documents(fake_model(tokens=48, hit=True), article_rows(1), sink, log)
    assert res.records[0]["hit_token_limit"] is True and res.records[0]["summary_tokens"] == 48
    assert "48+" in [ln for ln in log.lines if ln.startswith("[")][0]


# ---- the closing report -----------------------------------------------------------------------

def test_report_prints_median_first_five_summaries_cut_count_and_skip_count():
    log = Recorder()
    records = [{"index": i, "summary": f"sum{i}", "seconds": float(i + 1), "hit_token_limit": i < 2} for i in range(7)]
    qg.report("qwen3-0.6b", records, [(9, "RuntimeError: x")], log)
    text = "\n".join(log.lines)
    assert "median seconds per summary: 4.00" in text
    assert "sum0" in text and "sum4" in text and "sum5" not in text
    assert "cut at 48 tokens: 2" in text
    assert "skipped: 1" in text and "9" in text.split("skipped: 1")[1]
    assert "qwen3-0.6b: summaries written: 7" in text


def test_report_with_nothing_produced_does_not_divide_by_zero():
    log = Recorder()
    qg.report("qwen3-1.7b", [], [(0, "RuntimeError: x")], log)
    text = "\n".join(log.lines)
    assert "median seconds per summary: n/a" in text and "skipped: 1" in text


# ---- resuming ---------------------------------------------------------------------------------

def test_read_done_is_kept_per_system(tmp_path):
    p = write_jsonl(tmp_path / "q.jsonl", [{"system": "qwen3-0.6b", "index": 0}, {"system": "qwen3-0.6b", "index": 1},
                                           {"system": "qwen3-1.7b", "index": 0}])
    assert qg.read_done(p) == {("qwen3-0.6b", 0), ("qwen3-0.6b", 1), ("qwen3-1.7b", 0)}


def test_read_done_names_the_line_of_a_damaged_record(tmp_path):
    p = tmp_path / "q.jsonl"
    p.write_text('{"system": "qwen3-0.6b", "index": 0}\nnot json\n', encoding="utf-8")
    with pytest.raises(qg.UserError) as e:
        qg.read_done(p)
    assert "line 2" in str(e.value)


def test_read_done_refuses_a_record_for_an_unknown_system(tmp_path):
    p = write_jsonl(tmp_path / "q.jsonl", [{"system": "gpt-9", "index": 0}])
    with pytest.raises(qg.UserError) as e:
        qg.read_done(p)
    assert "line 1" in str(e.value)


# ---- main -------------------------------------------------------------------------------------

LINE = "Decision 2.3: USABLE. fake"


def run_main(args, tmp_path, capsys, models=None, precondition=None, n_articles=6):
    """Run main with fake models. `models` maps system -> Model; `loads` records which systems were loaded."""
    models = models or {s: fake_model(s) for s in qg.SYSTEMS}
    loads = []

    def loader(a, system):
        loads.append(system)
        return models[system]

    articles = tmp_path / "ncm.jsonl"
    if not articles.exists():
        write_jsonl(articles, article_rows(n_articles))
    base = ["--articles", str(articles)]
    if "--out" not in args:
        base += ["--out", str(tmp_path / "q.jsonl")]
    code = qg.main(base + args, loader=loader, precondition=precondition or (lambda v, n: LINE))
    cap = capsys.readouterr()
    return code, cap, loads


def test_main_happy_path_runs_both_systems_on_the_same_documents(tmp_path, capsys):
    code, cap, loads = run_main(["--n", "4"], tmp_path, capsys)
    assert code == 0 and loads == ["qwen3-0.6b", "qwen3-1.7b"]
    rows = [json.loads(line) for line in (tmp_path / "q.jsonl").read_text().splitlines()]
    for system in qg.SYSTEMS:
        assert [r["index"] for r in rows if r["system"] == system] == [0, 1, 2, 3]
    assert cap.out.count("median seconds per summary") == 2 and LINE in cap.out


def test_main_runs_only_the_system_asked_for(tmp_path, capsys):
    code, _, loads = run_main(["--n", "2", "--system", "qwen3-1.7b"], tmp_path, capsys)
    assert code == 0 and loads == ["qwen3-1.7b"]
    rows = [json.loads(line) for line in (tmp_path / "q.jsonl").read_text().splitlines()]
    assert {r["system"] for r in rows} == {"qwen3-1.7b"}


def test_main_rejects_an_unknown_system(tmp_path, capsys):
    with pytest.raises(SystemExit):
        run_main(["--n", "2", "--system", "gpt-9"], tmp_path, capsys)
    assert "invalid choice" in capsys.readouterr().err


def test_main_stops_before_loading_anything_when_the_scorer_is_not_usable(tmp_path, capsys):
    def refuse(validation, notes):
        raise qg.UserError("the scorer is not usable here; stop the plan at task 2.3")

    code, cap, loads = run_main(["--n", "2"], tmp_path, capsys, precondition=refuse)
    assert code == 1 and "not usable" in cap.err and "Traceback" not in cap.err
    assert loads == [] and not (tmp_path / "q.jsonl").exists()


def test_main_passes_the_validation_and_notes_paths_to_the_precondition(tmp_path, capsys):
    got = []
    run_main(["--n", "1", "--system", "qwen3-0.6b", "--validation", "V.json", "--notes", "N.md"], tmp_path, capsys,
             precondition=lambda v, n: got.append((str(v), str(n))) or LINE)
    assert got == [("V.json", "N.md")]


def test_main_refuses_to_overwrite_an_existing_output(tmp_path, capsys):
    out = tmp_path / "q.jsonl"
    out.write_text('{"system": "qwen3-0.6b", "index": 0}\n')
    code, cap, loads = run_main(["--n", "2", "--out", str(out)], tmp_path, capsys)
    assert code == 1 and str(out) in cap.err and "--resume" in cap.err and loads == []
    assert out.read_text() == '{"system": "qwen3-0.6b", "index": 0}\n'


def test_main_resume_skips_finished_documents_per_system_and_appends(tmp_path, capsys):
    run_main(["--n", "2", "--system", "qwen3-0.6b"], tmp_path, capsys)
    code, cap, _ = run_main(["--n", "4", "--resume"], tmp_path, capsys)
    assert code == 0
    rows = [json.loads(line) for line in (tmp_path / "q.jsonl").read_text().splitlines()]
    small = [r["index"] for r in rows if r["system"] == "qwen3-0.6b"]
    big = [r["index"] for r in rows if r["system"] == "qwen3-1.7b"]
    assert small == [0, 1, 2, 3] and big == [0, 1, 2, 3]
    assert "already done: 2" in cap.out


def test_main_resume_with_everything_done_loads_no_model(tmp_path, capsys):
    run_main(["--n", "2"], tmp_path, capsys)
    code, cap, loads = run_main(["--n", "2", "--resume"], tmp_path, capsys)
    assert code == 0 and loads == [] and "nothing to do" in cap.out


def test_main_resume_on_a_damaged_file_names_the_line(tmp_path, capsys):
    out = tmp_path / "q.jsonl"
    out.write_text('{"system": "qwen3-0.6b", "index": 0}\nnot json\n')
    code, cap, _ = run_main(["--n", "2", "--resume", "--out", str(out)], tmp_path, capsys)
    assert code == 1 and "line 2" in cap.err and "Traceback" not in cap.err


def test_main_range_past_the_articles_fails_before_any_model_loads(tmp_path, capsys):
    code, cap, loads = run_main(["--n", "50"], tmp_path, capsys)
    assert code == 1 and "ncm_generate.py" in cap.err and loads == [] and not (tmp_path / "q.jsonl").exists()


def test_main_a_model_that_cannot_be_loaded_stops_with_one_line(tmp_path, capsys):
    def loader(a, system):
        raise qg.UserError("could not download Qwen/Qwen3-0.6B (HTTP 403)")

    write_jsonl(tmp_path / "ncm.jsonl", article_rows(3))
    code = qg.main(["--articles", str(tmp_path / "ncm.jsonl"), "--out", str(tmp_path / "q.jsonl"), "--n", "2"],
                   loader=loader, precondition=lambda v, n: LINE)
    cap = capsys.readouterr()
    assert code == 1 and "HTTP 403" in cap.err and "Traceback" not in cap.err


def test_main_exits_nonzero_when_nothing_was_produced(tmp_path, capsys):
    models = {s: fake_model(s, fail_on=["Article"]) for s in qg.SYSTEMS}
    code, cap, _ = run_main(["--n", "2"], tmp_path, capsys, models=models)
    assert code == 1 and "skipped: 2" in cap.out


def test_main_creates_the_output_directory(tmp_path, capsys):
    out = tmp_path / "a" / "b" / "q.jsonl"
    code, _, _ = run_main(["--n", "1", "--system", "qwen3-0.6b", "--out", str(out)], tmp_path, capsys)
    assert code == 0 and out.exists()


# ---- the real command line (no torch needed: these errors fire before any import of it) ----------

def run_cli(tmp_path, *args):
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, timeout=120,
                          cwd=tmp_path)


def test_cli_stops_on_a_notes_file_without_the_decision_line(tmp_path):
    notes = tmp_path / "notes.md"
    notes.write_text("nothing here\n")
    write_jsonl(tmp_path / "ncm.jsonl", article_rows(2))
    r = run_cli(tmp_path, "--n", "1", "--articles", str(tmp_path / "ncm.jsonl"), "--notes", str(notes),
                "--out", str(tmp_path / "q.jsonl"))
    assert r.returncode == 1 and "Decision 2.3" in r.stderr and "Traceback" not in r.stderr
    assert not (tmp_path / "q.jsonl").exists()


def test_cli_missing_articles_file_is_named(tmp_path):
    r = run_cli(tmp_path, "--n", "1", "--articles", str(tmp_path / "none.jsonl"), "--out", str(tmp_path / "q.jsonl"))
    assert r.returncode == 1 and "none.jsonl" in r.stderr and "Traceback" not in r.stderr


def run_cli_without_torch(tmp_path, *args):
    """Run the script as `__main__` with `import torch` made to fail, whichever interpreter runs the tests.

    The first version of this test ran the script as it was and checked for torch afterwards. Under an
    interpreter that has torch and transformers (the project's .venv) it then loaded the real Qwen3-0.6B
    model and ran past the timeout. Putting None in `sys.modules` makes the import raise, so no model can load.
    """
    snippet = ("import sys, runpy; sys.path.insert(0, sys.argv[1]); sys.modules['torch'] = None; "
               "script = sys.argv[2]; sys.argv = [script] + sys.argv[3:]; runpy.run_path(script, run_name='__main__')")
    return subprocess.run([sys.executable, "-c", snippet, str(ROOT), str(SCRIPT), *args], capture_output=True,
                          text=True, timeout=60, cwd=tmp_path)


def test_cli_missing_torch_is_explained_not_dumped(tmp_path):
    """Without torch the message says which interpreter to use, with no traceback and no output file."""
    write_jsonl(tmp_path / "ncm.jsonl", article_rows(2))
    r = run_cli_without_torch(tmp_path, "--n", "1", "--articles", str(tmp_path / "ncm.jsonl"),
                              "--out", str(tmp_path / "q.jsonl"))
    assert r.returncode == 1
    assert "cannot import torch" in r.stderr and "ncm-study" in r.stderr and "Traceback" not in r.stderr
    assert not (tmp_path / "q.jsonl").exists() or (tmp_path / "q.jsonl").read_text() == ""


def test_the_committed_decision_line_satisfies_the_precondition():
    """The real files: what the script checks before it loads a model."""
    import score_faithfulness as sf
    assert qg.require_usable_scorer is sf.require_usable_scorer
    line = sf.require_usable_scorer(sf.RESULTS / "scorer_validation.json", sf.DEFAULT_NOTES)
    assert line.startswith("Decision 2.3: USABLE")
