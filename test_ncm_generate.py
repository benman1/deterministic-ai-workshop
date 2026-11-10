"""Tests for ncm_generate.py: summaries from the released NCM checkpoint, one JSON line per document.

The model itself needs torch and a 640 MB checkpoint, so these tests use a fake model with the same
interface. Loading the real model is checked by running the script (see docs/ncm_faithfulness_notes.md).
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

import ncm_generate as ng

ROOT = Path(__file__).parent
SCRIPT = ROOT / "ncm_generate.py"
PAD = 50257
P = 8  # a short prefix keeps the fixtures readable; the real one is 512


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


def item(n_real, tail=(7, 7)):
    """An XSum-style passage: n_real article ids, PAD up to the prefix length, then the reference tail."""
    return [100 + k for k in range(n_real)] + [PAD] * (P - n_real) + list(tail)


def fake_decode(ids):
    return " ".join(str(t) for t in ids)


def fake_model(items, fail_on=()):
    """generate() returns 's<first id>' per prefix and raises when a prefix holds a poisoned id."""
    def generate(prefixes):
        out = []
        for p in prefixes:
            if p[0] in fail_on:
                raise RuntimeError(f"boom on {p[0]}")
            out.append(f"s{p[0]}")
        return out
    return ng.Model(items=items, generate=generate, decode=fake_decode, pad_id=PAD, prefix_len=P, label="fake")


def docs(n=5):
    return [[1000 * (k + 1) + j for j in range(P)] + [7, 7] for k in range(n)]


# ---- prefix and record ------------------------------------------------------------------------

def test_prefix_ids_pads_a_short_article_like_the_evaluation_script():
    assert ng.prefix_ids([5, 6, 7], PAD, 6) == [5, 6, 7, PAD, PAD, PAD]


def test_prefix_ids_cuts_a_long_article_and_leaves_an_exact_one_alone():
    assert ng.prefix_ids(list(range(10)), PAD, 6) == [0, 1, 2, 3, 4, 5]
    assert ng.prefix_ids([1, 2, 3], PAD, 3) == [1, 2, 3]


def test_prefix_ids_of_an_empty_article_is_all_padding():
    assert ng.prefix_ids([], PAD, 4) == [PAD] * 4


def test_record_reports_real_tokens_not_the_padded_length():
    r = ng.make_record(3, item(5), "a summary", 1.23456, 1, fake_decode, PAD, P)
    assert r == {"index": 3, "article_tokens": 5, "truncated": False,
                 "article": "100 101 102 103 104", "summary": "a summary", "seconds": 1.235, "batch_size": 1}


def test_record_marks_an_article_with_no_padding_as_possibly_cut():
    r = ng.make_record(0, item(P), "x", 1.0, 1, fake_decode, PAD, P)
    assert r["article_tokens"] == P and r["truncated"] is True


def test_record_article_text_excludes_the_reference_tail():
    r = ng.make_record(0, item(3, tail=(555, 556)), "x", 1.0, 1, fake_decode, PAD, P)
    assert "555" not in r["article"] and "556" not in r["article"]


def test_record_of_an_empty_article_has_empty_text():
    r = ng.make_record(0, item(0), "x", 1.0, 1, fake_decode, PAD, P)
    assert r["article_tokens"] == 0 and r["article"] == ""


# ---- range -----------------------------------------------------------------------------------

@pytest.mark.parametrize("start, end, n, total, expected", [
    (0, None, 20, 100, (0, 20)),
    (5, None, 20, 100, (5, 25)),
    (3, 7, None, 100, (3, 7)),
    (0, None, None, 4, (0, 4)),         # no limit given: everything
    (98, None, 2, 100, (98, 100)),      # the last document is allowed
])
def test_resolve_range(start, end, n, total, expected):
    assert ng.resolve_range(start, end, n, total) == expected


@pytest.mark.parametrize("start, end, n, total, fragment", [
    (0, None, 101, 100, "only 100 documents"),
    (0, 101, None, 100, "only 100 documents"),
    (-1, None, 5, 100, "start"),
    (5, 5, None, 100, "empty"),
    (7, 5, None, 100, "empty"),
    (0, None, 0, 100, "empty"),
    (100, None, 1, 100, "only 100 documents"),
    (0, 5, 5, 100, "not both"),
])
def test_resolve_range_rejects_bad_ranges_with_a_clear_message(start, end, n, total, fragment):
    with pytest.raises(ng.UserError) as e:
        ng.resolve_range(start, end, n, total)
    assert fragment in str(e.value)


# ---- the loop --------------------------------------------------------------------------------

def test_loop_writes_one_json_line_and_one_log_line_per_document(tmp_path):
    out, log = tmp_path / "o.jsonl", Recorder()
    with out.open("w") as sink:
        res = ng.generate_documents(fake_model(docs(5)), [0, 1, 2, 3, 4], sink, log)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["index"] for r in rows] == [0, 1, 2, 3, 4]
    assert [r["summary"] for r in rows] == ["s1000", "s2000", "s3000", "s4000", "s5000"]
    assert len(res.records) == 5 and res.skipped == []
    doc_lines = [ln for ln in log.lines if ln.startswith("[")]
    assert len(doc_lines) == 5 and "doc 0" in doc_lines[0] and "s1000" in doc_lines[0]


def test_every_log_line_is_flushed_before_the_next_one(tmp_path):
    log = Recorder()
    with (tmp_path / "o.jsonl").open("w") as sink:
        ng.generate_documents(fake_model(docs(3)), [0, 1, 2], sink, log)
    writes = [i for i, (k, _) in enumerate(log.events) if k == "write"]
    for i in writes:
        assert log.events[i + 1][0] == "flush", f"write at event {i} is not followed by a flush"


def test_the_jsonl_file_is_complete_after_each_document(tmp_path):
    """A killed run must lose at most the document in progress: lines reach the file as they are made."""
    seen = []
    items = docs(3)

    def generate(prefixes):
        seen.append(len((tmp_path / "o.jsonl").read_text().splitlines()))
        return ["x"]

    model = ng.Model(items, generate, fake_decode, PAD, P, "fake")
    with (tmp_path / "o.jsonl").open("w") as sink:
        ng.generate_documents(model, [0, 1, 2], sink, Recorder())
    assert seen == [0, 1, 2]


def test_a_failing_document_is_logged_with_its_index_and_skipped(tmp_path):
    out, log = tmp_path / "o.jsonl", Recorder()
    with out.open("w") as sink:
        res = ng.generate_documents(fake_model(docs(4), fail_on={3000}), [0, 1, 2, 3], sink, log)
    assert [r["index"] for r in res.records] == [0, 1, 3]
    assert [i for i, _ in res.skipped] == [2]
    assert "boom on 3000" in res.skipped[0][1]
    assert any(ln.startswith("SKIP doc 2") and "boom on 3000" in ln for ln in log.lines)
    assert len(out.read_text().splitlines()) == 3


def test_a_failed_batch_is_retried_one_document_at_a_time(tmp_path):
    with (tmp_path / "o.jsonl").open("w") as sink:
        res = ng.generate_documents(fake_model(docs(4), fail_on={2000}), [0, 1, 2, 3], sink, Recorder(), batch_size=4)
    assert [r["index"] for r in res.records] == [0, 2, 3]
    assert [i for i, _ in res.skipped] == [1]
    assert all(r["batch_size"] == 1 for r in res.records)   # the retry ran them singly, and says so


def test_seconds_are_the_batch_time_shared_by_its_documents(tmp_path):
    ticks = iter([10.0, 16.0])
    with (tmp_path / "o.jsonl").open("w") as sink:
        res = ng.generate_documents(fake_model(docs(3)), [0, 1, 2], sink, Recorder(), batch_size=3,
                                    clock=lambda: next(ticks))
    assert [r["seconds"] for r in res.records] == [2.0, 2.0, 2.0]
    assert [r["batch_size"] for r in res.records] == [3, 3, 3]


def test_an_empty_summary_is_written_not_skipped(tmp_path):
    model = ng.Model(docs(1), lambda ps: [""], fake_decode, PAD, P, "fake")
    with (tmp_path / "o.jsonl").open("w") as sink:
        res = ng.generate_documents(model, [0], sink, Recorder())
    assert res.records[0]["summary"] == "" and res.skipped == []


def test_a_generator_that_returns_the_wrong_count_is_a_failure_not_a_misalignment(tmp_path):
    model = ng.Model(docs(2), lambda ps: ["only one"], fake_decode, PAD, P, "fake")
    with (tmp_path / "o.jsonl").open("w") as sink:
        res = ng.generate_documents(model, [0, 1], sink, Recorder(), batch_size=2)
    # the pair fails together, then each is retried alone and gets one summary back
    assert [r["index"] for r in res.records] == [0, 1] and res.skipped == []


# ---- the closing report ----------------------------------------------------------------------

def test_median_seconds():
    assert ng.median_seconds([{"seconds": s} for s in (3.0, 1.0, 2.0)]) == 2.0
    assert ng.median_seconds([{"seconds": s} for s in (1.0, 2.0)]) == 1.5
    assert ng.median_seconds([]) is None


def test_report_prints_median_first_five_summaries_and_skip_count():
    log = Recorder()
    records = [{"index": i, "summary": f"sum{i}", "seconds": float(i + 1)} for i in range(7)]
    ng.report(records, [(9, "RuntimeError: x")], log)
    text = "\n".join(log.lines)
    assert "median seconds per summary: 4.00" in text
    assert "sum0" in text and "sum4" in text and "sum5" not in text
    assert "skipped: 1" in text and "9" in text.split("skipped: 1")[1]


def test_report_with_nothing_produced_does_not_divide_by_zero():
    log = Recorder()
    ng.report([], [(0, "RuntimeError: x")], log)
    text = "\n".join(log.lines)
    assert "median seconds per summary: n/a" in text and "skipped: 1" in text


# ---- main ------------------------------------------------------------------------------------

def run_main(args, model, capsys):
    code = ng.main(args, loader=lambda a: model)
    return code, capsys.readouterr()


def test_main_happy_path_writes_n_documents(tmp_path, capsys):
    out = tmp_path / "ncm.jsonl"
    code, cap = run_main(["--n", "4", "--out", str(out)], fake_model(docs(6)), capsys)
    assert code == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["index"] for r in rows] == [0, 1, 2, 3]
    assert all(r["article"] for r in rows)
    assert "median seconds per summary" in cap.out and "skipped: 0" in cap.out


def test_main_refuses_to_overwrite_an_existing_output(tmp_path, capsys):
    out = tmp_path / "ncm.jsonl"
    out.write_text('{"index": 0}\n')
    code, cap = run_main(["--n", "2", "--out", str(out)], fake_model(docs(3)), capsys)
    assert code == 1 and str(out) in cap.err and "--resume" in cap.err
    assert out.read_text() == '{"index": 0}\n'


def test_main_resume_skips_finished_documents_and_appends(tmp_path, capsys):
    out = tmp_path / "ncm.jsonl"
    run_main(["--n", "2", "--out", str(out)], fake_model(docs(6)), capsys)
    code, cap = run_main(["--n", "4", "--resume", "--out", str(out)], fake_model(docs(6)), capsys)
    assert code == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["index"] for r in rows] == [0, 1, 2, 3]
    assert "already done: 2" in cap.out


def test_main_resume_on_a_damaged_file_names_the_line(tmp_path, capsys):
    out = tmp_path / "ncm.jsonl"
    out.write_text('{"index": 0}\nnot json\n')
    code, cap = run_main(["--n", "2", "--resume", "--out", str(out)], fake_model(docs(3)), capsys)
    assert code == 1 and "line 2" in cap.err and "Traceback" not in cap.err


def test_main_out_of_range_fails_with_a_clear_message(tmp_path, capsys):
    out = tmp_path / "ncm.jsonl"
    code, cap = run_main(["--n", "50", "--out", str(out)], fake_model(docs(6)), capsys)
    assert code == 1 and "only 6 documents" in cap.err and not out.exists()


def test_main_exits_nonzero_when_nothing_was_produced(tmp_path, capsys):
    code, cap = run_main(["--n", "2", "--out", str(tmp_path / "o.jsonl")],
                         fake_model(docs(2), fail_on={1000, 2000}), capsys)
    assert code == 1 and "skipped: 2" in cap.out


def test_main_creates_the_output_directory(tmp_path, capsys):
    out = tmp_path / "a" / "b" / "ncm.jsonl"
    code, _ = run_main(["--n", "1", "--out", str(out)], fake_model(docs(2)), capsys)
    assert code == 0 and out.exists()


# ---- the real loader's errors (no torch needed: they fire before any import of it) --------------

def make_study(tmp_path):
    ncm = tmp_path / "ncm"
    (ncm / "config").mkdir(parents=True)
    cfg = ncm / "config" / "xsum.yaml"
    cfg.write_text("task: xsum\n")
    return ncm, cfg


def run_cli(*args):
    return subprocess.run([sys.executable, "-I", str(SCRIPT), *args], capture_output=True, text=True, timeout=60)


def test_missing_checkpoint_dir_fails_with_the_path_and_no_traceback(tmp_path):
    ncm, cfg = make_study(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    missing = tmp_path / "no_such_checkpoint"
    r = run_cli("--n", "1", "--ncm-root", str(ncm), "--config", str(cfg), "--checkpoint-dir", str(missing),
                "--data-dir", str(data), "--out", str(tmp_path / "o.jsonl"))
    assert r.returncode == 1
    assert str(missing) in r.stderr and "Traceback" not in r.stderr
    assert not (tmp_path / "o.jsonl").exists()


def test_missing_ncm_root_config_and_data_dir_are_each_named(tmp_path):
    ncm, cfg = make_study(tmp_path)
    ck = tmp_path / "ck"
    ck.mkdir()
    base = ["--n", "1", "--out", str(tmp_path / "o.jsonl")]
    r = run_cli(*base, "--ncm-root", str(tmp_path / "nope"), "--config", str(cfg), "--checkpoint-dir", str(ck))
    assert r.returncode == 1 and str(tmp_path / "nope") in r.stderr and "Traceback" not in r.stderr
    r = run_cli(*base, "--ncm-root", str(ncm), "--config", str(tmp_path / "nope.yaml"), "--checkpoint-dir", str(ck))
    assert r.returncode == 1 and "nope.yaml" in r.stderr and "Traceback" not in r.stderr
    r = run_cli(*base, "--ncm-root", str(ncm), "--config", str(cfg), "--checkpoint-dir", str(ck),
                "--data-dir", str(tmp_path / "no_data"))
    assert r.returncode == 1 and "no_data" in r.stderr and "Traceback" not in r.stderr


def test_missing_torch_is_explained_not_dumped(tmp_path):
    """Run under -I with the workshop interpreter, which has no torch: the message must say what to do."""
    ncm, cfg = make_study(tmp_path)
    ck, data = tmp_path / "ck", tmp_path / "data"
    ck.mkdir()
    data.mkdir()
    r = run_cli("--n", "1", "--ncm-root", str(ncm), "--config", str(cfg), "--checkpoint-dir", str(ck),
                "--data-dir", str(data), "--out", str(tmp_path / "o.jsonl"))
    try:
        import torch  # noqa: F401
        import omegaconf  # noqa: F401
    except ImportError:
        assert r.returncode == 1 and "ncm-study" in r.stderr and "Traceback" not in r.stderr
    else:
        pytest.skip("this interpreter has torch and omegaconf")
