"""Tests for reference_control.py: the human reference summary as a control row, on the text NCM read.

The real script needs the GPT-2 tokenizer and NCM's data files, so these tests use a fake tokenizer (one id
per word) and small in-memory passages with the layout of NCM's `passages.pickle`: article ids, padding up to
the prefix length, then the reference ids, the end-of-text id and padding. Running the script on the real
files is checked in docs/ncm_faithfulness_notes.md.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

import qwen_generate as qg
import reference_control as rc

ROOT = Path(__file__).parent
SCRIPT = ROOT / "reference_control.py"

PAD, EOS, PREFIX = 99, 98, 6        # a prefix of 6 ids instead of 512; a reference slot of 4 ids instead of 48
REF_SLOT = 4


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


class Vocab:
    """One id per word, learned as words are met; id 0 up. `decode` drops PAD and EOS like the real one does."""

    def __init__(self):
        self.ids = {}

    def encode(self, text):
        return [self.ids.setdefault(w, len(self.ids)) for w in text.split()]

    def decode(self, ids):
        back = {v: k for k, v in self.ids.items()}
        return " ".join(back[i] for i in ids if i not in (PAD, EOS))


def make_source(articles, refs, vocab=None, items_refs=None):
    """A Source. `items_refs[i]` is the reference text whose ids sit in the passages (default: refs[i], cut to
    REF_SLOT - 1 words as the dataset does); `refs` is what reference_summaries.pickle holds."""
    vocab = vocab or Vocab()
    items = []
    for i, art in enumerate(articles):
        a = vocab.encode(art)[:PREFIX]
        a = a + [PAD] * (PREFIX - len(a))
        r = vocab.encode((items_refs or refs)[i])[:REF_SLOT - 1] + [EOS]
        r = r + [PAD] * (REF_SLOT - len(r))
        items.append(a + r)
    return rc.Source(items, list(refs), vocab.encode, vocab.decode, PAD, EOS, PREFIX, "fake"), vocab


def article_rows(articles):
    """What ncm_generate.py wrote: the decoded article text per document."""
    vocab = Vocab()
    return [{"index": i, "article": vocab.decode(vocab.encode(a)[:PREFIX]), "summary": "ncm"}
            for i, a in enumerate(articles)]


ARTICLES = ["one two three four", "five six seven eight nine", "ten eleven", "a b c d e f g h", "x y z"]
REFS = ["red blue", "green blue red", "one", "alpha beta gamma", "cat dog"]


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


# ---- the reference ids -------------------------------------------------------------------------

def test_reference_ids_stop_at_the_end_of_text_id_and_drop_padding():
    item = [1, 2, 3, PAD, PAD, PAD, 10, 11, EOS, PAD]
    assert rc.reference_ids(item, PREFIX, PAD, EOS) == [10, 11]


def test_reference_ids_keep_everything_when_no_end_of_text_id_is_there():
    item = [1, 2, 3, PAD, PAD, PAD, 10, 11, 12, 13]
    assert rc.reference_ids(item, PREFIX, PAD, EOS) == [10, 11, 12, 13]


def test_reference_ids_are_empty_when_the_slot_holds_only_the_end_marker_or_padding():
    assert rc.reference_ids([1] * PREFIX + [EOS, PAD, PAD, PAD], PREFIX, PAD, EOS) == []
    assert rc.reference_ids([1] * PREFIX + [PAD] * REF_SLOT, PREFIX, PAD, EOS) == []
    assert rc.reference_ids([1] * PREFIX, PREFIX, PAD, EOS) == []


def test_reference_ids_never_read_the_article_part():
    item = [5, 6, 7, 8, 9, EOS, 10, 11, EOS, PAD]
    assert rc.reference_ids(item, PREFIX, PAD, EOS) == [10, 11]


# ---- one record --------------------------------------------------------------------------------

def test_make_record_has_the_fields_the_scorer_and_the_report_need():
    src, _ = make_source(ARTICLES, REFS)
    rows = article_rows(ARTICLES)
    rec = rc.make_record(src, 1, rows[1]["article"])
    assert rec == {"system": "reference", "index": 1, "summary": "green blue red", "summary_tokens": 3,
                   "hit_token_limit": False, "article_sha256": qg.article_hash(rows[1]["article"])}


def test_a_reference_the_dataset_cut_is_marked_as_cut_and_the_cut_text_is_kept():
    long_ref = "one two three four five"          # 5 words; the slot keeps 3 and the end marker
    src, _ = make_source(["a b"], [long_ref])
    rec = rc.make_record(src, 0, article_rows(["a b"])[0]["article"])
    assert rec["summary"] == "one two three" and rec["summary_tokens"] == 3 and rec["hit_token_limit"] is True


def test_a_reference_that_exactly_fills_the_slot_is_not_marked_as_cut():
    src, _ = make_source(["a b"], ["one two three"])
    rec = rc.make_record(src, 0, article_rows(["a b"])[0]["article"])
    assert rec["summary_tokens"] == 3 and rec["hit_token_limit"] is False


def test_an_empty_reference_is_kept_not_dropped():
    src, _ = make_source(["a b"], [""])
    rec = rc.make_record(src, 0, article_rows(["a b"])[0]["article"])
    assert rec["summary"] == "" and rec["summary_tokens"] == 0 and rec["hit_token_limit"] is False


def test_make_record_refuses_an_article_that_differs_from_the_one_ncm_read():
    src, _ = make_source(ARTICLES, REFS)
    with pytest.raises(rc.UserError) as e:
        rc.make_record(src, 2, "some other text")
    msg = str(e.value)
    assert "document 2" in msg and "article" in msg


def test_make_record_refuses_two_reference_files_that_disagree():
    src, _ = make_source(ARTICLES, REFS, items_refs=["red blue", "green blue red", "ONE", "alpha beta gamma", "cat dog"])
    with pytest.raises(rc.UserError) as e:
        rc.make_record(src, 2, article_rows(ARTICLES)[2]["article"])
    assert "document 2" in str(e.value) and "reference_summaries" in str(e.value)


def test_make_record_names_a_document_the_passages_do_not_hold():
    src, _ = make_source(ARTICLES, REFS)
    with pytest.raises(rc.UserError) as e:
        rc.make_record(src, 7, "x")
    assert "document 7" in str(e.value) and "5 documents" in str(e.value)


# ---- the loop ----------------------------------------------------------------------------------

def test_the_loop_returns_one_record_and_one_log_line_per_document():
    src, _ = make_source(ARTICLES, REFS)
    log = Recorder()
    recs = rc.build_records(src, article_rows(ARTICLES)[:4], log)
    assert [r["index"] for r in recs] == [0, 1, 2, 3]
    assert len(log.lines) == 4 and log.lines[0].startswith("[1/4] reference doc 0")
    assert "red blue" in log.lines[0]


def test_every_log_line_is_flushed_before_the_next_one():
    src, _ = make_source(ARTICLES, REFS)
    log = Recorder()
    rc.build_records(src, article_rows(ARTICLES), log)
    kinds = [k for k, _ in log.events]
    for i, k in enumerate(kinds):
        if k == "write":
            assert i + 1 < len(kinds) and kinds[i + 1] == "flush"


def test_the_log_line_marks_a_cut_reference_with_a_plus():
    src, _ = make_source(["a b"], ["one two three four five"])
    log = Recorder()
    rc.build_records(src, article_rows(["a b"]), log)
    assert "3+ tokens" in log.lines[0]


def test_the_loop_stops_on_the_first_document_that_does_not_match():
    src, _ = make_source(ARTICLES, REFS)
    rows = article_rows(ARTICLES)
    rows[3] = dict(rows[3], article="tampered")
    with pytest.raises(rc.UserError) as e:
        rc.build_records(src, rows, Recorder())
    assert "document 3" in str(e.value)


def test_a_source_with_different_numbers_of_passages_and_references_is_refused():
    src, _ = make_source(ARTICLES, REFS)
    bad = src._replace(refs=src.refs[:-1])
    with pytest.raises(rc.UserError) as e:
        rc.build_records(bad, article_rows(ARTICLES), Recorder())
    assert "5" in str(e.value) and "4" in str(e.value)


def test_report_prints_the_median_length_cut_count_and_the_first_five_references():
    log = Recorder()
    recs = [{"index": i, "summary": f"ref {i}", "summary_tokens": t, "hit_token_limit": t == 47}
            for i, t in enumerate([10, 20, 47, 30, 40, 50])]
    rc.report(recs, log)
    text = "\n".join(log.lines)
    assert "references written: 6" in text and "median tokens per reference: 35.0" in text
    assert "cut at the dataset's limit: 1" in text
    assert text.count("  doc ") == 5 and "doc 4: ref 4" in text and "doc 5:" not in text


def test_report_with_nothing_does_not_divide_by_zero():
    log = Recorder()
    rc.report([], log)
    assert "references written: 0" in "\n".join(log.lines) and "n/a" in "\n".join(log.lines)


# ---- the indices check -------------------------------------------------------------------------

def files_for(tmp_path, ref=(0, 1, 2), ncm=(0, 1, 2), q06=(0, 1, 2), q17=(0, 1, 2)):
    ncm_p = write_jsonl(tmp_path / "ncm.jsonl", [{"index": i, "article": "a"} for i in ncm])
    q_p = write_jsonl(tmp_path / "q.jsonl", [{"system": "qwen3-0.6b", "index": i} for i in q06]
                      + [{"system": "qwen3-1.7b", "index": i} for i in q17])
    r_p = write_jsonl(tmp_path / "r.jsonl", [{"system": "reference", "index": i} for i in ref])
    return r_p, ncm_p, q_p


def test_check_passes_when_all_four_systems_hold_the_same_indices(tmp_path):
    r, n, q = files_for(tmp_path)
    msg = rc.check_same_indices(r, n, q)
    assert "3 documents" in msg and "same indices" in msg


def test_check_names_the_system_and_the_indices_that_differ(tmp_path):
    r, n, q = files_for(tmp_path, ref=(0, 1, 2, 3), q17=(0, 1))
    with pytest.raises(rc.UserError) as e:
        rc.check_same_indices(r, n, q)
    msg = str(e.value)
    assert "qwen3-1.7b" in msg and "missing 2" in msg and "reference" in msg and "extra 3" in msg


def test_check_refuses_a_system_with_no_rows_at_all(tmp_path):
    r, n, q = files_for(tmp_path, q06=())
    with pytest.raises(rc.UserError) as e:
        rc.check_same_indices(r, n, q)
    assert "qwen3-0.6b" in str(e.value)


def test_check_names_a_missing_file(tmp_path):
    r, n, q = files_for(tmp_path)
    with pytest.raises(rc.UserError) as e:
        rc.check_same_indices(r, n, tmp_path / "nope.jsonl")
    assert "nope.jsonl" in str(e.value)


def test_check_names_the_line_of_a_damaged_record(tmp_path):
    r, n, q = files_for(tmp_path)
    q.write_text(q.read_text() + "not json\n", encoding="utf-8")
    with pytest.raises(rc.UserError) as e:
        rc.check_same_indices(r, n, q)
    assert "line 7" in str(e.value)


# ---- main --------------------------------------------------------------------------------------

LINE = "Decision 2.3: USABLE. fake"


def run_main(args, tmp_path, capsys, source=None, precondition=None, n_articles=5, articles=None):
    """Run main with a fake source. `loads` counts how often the data was loaded."""
    src = source or make_source(ARTICLES, REFS)[0]
    loads = []

    def loader(a):
        loads.append(1)
        return src

    art = tmp_path / "ncm.jsonl"
    if not art.exists():
        write_jsonl(art, article_rows(articles or ARTICLES)[:n_articles])
    base = ["--articles", str(art)]
    if "--out" not in args:
        base += ["--out", str(tmp_path / "ref.jsonl")]
    code = rc.main(base + args, loader=loader, precondition=precondition or (lambda v, n: LINE))
    cap = capsys.readouterr()
    return code, cap, loads


def test_main_happy_path_writes_one_row_per_document_in_index_order(tmp_path, capsys):
    code, cap, loads = run_main(["--n", "4"], tmp_path, capsys)
    assert code == 0 and loads == [1]
    rows = [json.loads(x) for x in (tmp_path / "ref.jsonl").read_text().splitlines()]
    assert [r["index"] for r in rows] == [0, 1, 2, 3] and {r["system"] for r in rows} == {"reference"}
    assert "references written: 4" in cap.out and LINE in cap.out


def test_main_stops_before_loading_anything_when_the_scorer_is_not_usable(tmp_path, capsys):
    def refuse(validation, notes):
        raise rc.UserError("the scorer is not usable here; stop the plan at task 2.3")

    code, cap, loads = run_main(["--n", "2"], tmp_path, capsys, precondition=refuse)
    assert code == 1 and "not usable" in cap.err and "Traceback" not in cap.err
    assert loads == [] and not (tmp_path / "ref.jsonl").exists()


def test_main_passes_the_validation_and_notes_paths_to_the_precondition(tmp_path, capsys):
    got = []
    run_main(["--n", "1", "--validation", "V.json", "--notes", "N.md"], tmp_path, capsys,
             precondition=lambda v, n: got.append((str(v), str(n))) or LINE)
    assert got == [("V.json", "N.md")]


def test_main_refuses_to_overwrite_an_existing_output(tmp_path, capsys):
    out = tmp_path / "ref.jsonl"
    out.write_text("keep me\n")
    code, cap, loads = run_main(["--n", "2", "--out", str(out)], tmp_path, capsys)
    assert code == 1 and "already exists" in cap.err and "--resume" in cap.err
    assert out.read_text() == "keep me\n" and loads == []


def test_main_resume_appends_only_the_missing_documents(tmp_path, capsys):
    out = tmp_path / "ref.jsonl"
    run_main(["--n", "2", "--out", str(out)], tmp_path, capsys)
    first = out.read_text()
    code, cap, _ = run_main(["--n", "4", "--out", str(out), "--resume"], tmp_path, capsys)
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert code == 0 and out.read_text().startswith(first) and [r["index"] for r in rows] == [0, 1, 2, 3]


def test_main_resume_with_everything_done_loads_no_data_and_leaves_the_file_alone(tmp_path, capsys):
    out = tmp_path / "ref.jsonl"
    run_main(["--n", "3", "--out", str(out)], tmp_path, capsys)
    before = out.read_bytes()
    code, cap, loads = run_main(["--n", "3", "--out", str(out), "--resume"], tmp_path, capsys)
    assert code == 0 and "nothing to do" in cap.out and loads == [] and out.read_bytes() == before


def test_main_resume_on_a_damaged_file_names_the_line(tmp_path, capsys):
    out = tmp_path / "ref.jsonl"
    out.write_text('{"index": 0}\nnot json\n')
    code, cap, loads = run_main(["--n", "3", "--out", str(out), "--resume"], tmp_path, capsys)
    assert code == 1 and "line 2" in cap.err and loads == []


def test_main_a_range_past_the_articles_fails_naming_the_documents_before_loading(tmp_path, capsys):
    code, cap, loads = run_main(["--n", "9"], tmp_path, capsys)
    assert code == 1 and "ncm_generate.py" in cap.err and "Traceback" not in cap.err
    assert loads == [] and not (tmp_path / "ref.jsonl").exists()


def test_main_rejects_end_together_with_n(tmp_path, capsys):
    code, cap, loads = run_main(["--end", "3", "--n", "3"], tmp_path, capsys)
    assert code == 1 and "--end or --n" in cap.err and loads == []


def test_main_writes_no_file_when_one_document_does_not_match(tmp_path, capsys):
    bad, _ = make_source(["one two three four", "five six seven eight nine", "different words here"], REFS[:3])
    code, cap, _ = run_main(["--n", "3"], tmp_path, capsys, source=bad, n_articles=5)
    assert code == 1 and "document 2" in cap.err and "Traceback" not in cap.err
    assert not (tmp_path / "ref.jsonl").exists()


def test_main_creates_the_output_directory(tmp_path, capsys):
    out = tmp_path / "deep" / "er" / "ref.jsonl"
    code, _, _ = run_main(["--n", "1", "--out", str(out)], tmp_path, capsys)
    assert code == 0 and out.exists()


def test_main_check_compares_the_three_files_and_loads_nothing(tmp_path, capsys):
    r, n, q = files_for(tmp_path)
    code = rc.main(["--check", "--out", str(r), "--articles", str(n), "--qwen", str(q)],
                   loader=lambda a: pytest.fail("--check must not load data"),
                   precondition=lambda v, nn: pytest.fail("--check is read-only"))
    out = capsys.readouterr().out
    assert code == 0 and "same indices" in out


def test_main_check_exits_1_with_one_line_when_the_files_differ(tmp_path, capsys):
    r, n, q = files_for(tmp_path, ref=(0, 1))
    code = rc.main(["--check", "--out", str(r), "--articles", str(n), "--qwen", str(q)])
    err = capsys.readouterr().err
    assert code == 1 and err.startswith("error:") and "missing 2" in err and len(err.strip().splitlines()) == 1


# ---- the real command line (no tokenizer needed: these errors fire before any import of it) -------

def run_cli(tmp_path, *args):
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, timeout=120,
                          cwd=tmp_path)


def run_cli_without_transformers(tmp_path, *args):
    """Run the script as `__main__` with `import transformers` made to fail, whichever interpreter runs the tests
    (the same device as the Qwen script's test, so no tokenizer is ever loaded and nothing is skipped)."""
    snippet = ("import sys, runpy; sys.path.insert(0, sys.argv[1]); sys.modules['transformers'] = None; "
               "script = sys.argv[2]; sys.argv = [script] + sys.argv[3:]; runpy.run_path(script, run_name='__main__')")
    return subprocess.run([sys.executable, "-c", snippet, str(ROOT), str(SCRIPT), *args], capture_output=True,
                          text=True, timeout=60, cwd=tmp_path)


def test_cli_missing_articles_file_is_named(tmp_path):
    r = run_cli(tmp_path, "--n", "1", "--articles", str(tmp_path / "none.jsonl"), "--out", str(tmp_path / "r.jsonl"))
    assert r.returncode == 1 and "none.jsonl" in r.stderr and "Traceback" not in r.stderr


def test_cli_stops_on_a_notes_file_without_the_decision_line(tmp_path):
    notes = tmp_path / "notes.md"
    notes.write_text("nothing here\n")
    write_jsonl(tmp_path / "ncm.jsonl", article_rows(ARTICLES))
    r = run_cli(tmp_path, "--n", "1", "--articles", str(tmp_path / "ncm.jsonl"), "--notes", str(notes),
                "--out", str(tmp_path / "r.jsonl"))
    assert r.returncode == 1 and "Decision 2.3" in r.stderr and "Traceback" not in r.stderr
    assert not (tmp_path / "r.jsonl").exists()


def test_cli_missing_transformers_is_explained_not_dumped(tmp_path):
    write_jsonl(tmp_path / "ncm.jsonl", article_rows(ARTICLES))
    data = tmp_path / "data"
    data.mkdir()
    config = tmp_path / "xsum.yaml"
    config.write_text("task: xsum\n")
    r = run_cli_without_transformers(tmp_path, "--n", "1", "--articles", str(tmp_path / "ncm.jsonl"),
                                     "--out", str(tmp_path / "r.jsonl"), "--data-dir", str(data),
                                     "--config", str(config))
    assert r.returncode == 1 and "Traceback" not in r.stderr
    assert "ncm-study" in r.stderr
    assert not (tmp_path / "r.jsonl").exists()


def test_cli_missing_data_directory_is_named(tmp_path):
    write_jsonl(tmp_path / "ncm.jsonl", article_rows(ARTICLES))
    r = run_cli(tmp_path, "--n", "1", "--articles", str(tmp_path / "ncm.jsonl"), "--out", str(tmp_path / "r.jsonl"),
                "--data-dir", str(tmp_path / "no_such_dir"))
    assert r.returncode == 1 and "no_such_dir" in r.stderr and "Traceback" not in r.stderr
    assert not (tmp_path / "r.jsonl").exists()


# ---- the committed files -----------------------------------------------------------------------

def test_the_committed_control_file_has_the_same_indices_as_the_other_two():
    """Task 3.2's acceptance criterion, on the real files."""
    msg = rc.check_same_indices(rc.DEFAULT_OUT, rc.DEFAULT_ARTICLES, rc.DEFAULT_QWEN)
    assert "same indices" in msg


def test_the_committed_control_rows_read_the_text_ncm_read():
    arts = {json.loads(x)["index"]: json.loads(x)["article"] for x in rc.DEFAULT_ARTICLES.read_text().splitlines()}
    rows = [json.loads(x) for x in rc.DEFAULT_OUT.read_text().splitlines()]
    assert rows and all(r["system"] == "reference" for r in rows)
    assert all(r["article_sha256"] == qg.article_hash(arts[r["index"]]) for r in rows)
