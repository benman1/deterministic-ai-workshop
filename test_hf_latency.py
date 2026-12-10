"""Task 2.7 of docs/hf_release_plan.md: latency of the two packaged models, `release/hf/latency.py`.
Fails at import until that script exists.

The script times one message per call (batch of 1) at a fixed thread count over 100 test messages, prints one
flushed line per 10 messages, and writes a record. A second command merges records into the `latency_ms` block of a
`results.json`. The first groups test the building blocks with fake models (no weights, no network): the percentile
and summary, the message pick, the timing loop with a fake clock, the record, the merge into a copy of the real
`results.json`, and the command line with a fake loader. The last group checks the real runs: the logs, the records
and the `latency_ms` blocks of `release/hf/bge/results.json` (this Mac and Hetzner) and
`release/hf/qwen/results.json` (Hetzner)."""
import copy
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
HF = HERE / "release" / "hf"
BGE = HF / "bge"
QWEN = HF / "qwen"
SOURCES = HF / "sources"
sys.path.insert(0, str(HF))
sys.path.insert(0, str(QWEN))
sys.path.insert(0, str(HERE))

import latency as lat  # noqa: E402
import meridian as m  # noqa: E402

ROWS = SOURCES / "meridian_triage.jsonl"
MANIFEST = SOURCES / "MANIFEST.md"
DATA_SHA = "42c840012a8307c22d68acf1859865dfb2e4da9d12c29ecd37c138f1b822066b"
REQUIRED = ["machine", "threads", "dtype", "batch_size", "messages", "median", "p95"]


def _rows():
    return [json.loads(line) for line in ROWS.read_text().splitlines()]


def _test_rows():
    return [r for r in _rows() if r["split"] == "test"]


def _fake_record(**over):
    base = {"task": lat.TASK, "date": "2026-12-10T03:00:00+00:00", "model": "bge", "tag": "mac",
            "machine": "Test CPU, 4 logical cores, Linux 6", "threads": 4, "dtype": "float32", "batch_size": 1,
            "messages": 100, "warmup": 3, "selection": lat.SELECTION, "scope": lat.SCOPE,
            "percentile": lat.PERCENTILE, "median": 27.5, "p95": 31.0, "mean": 28.0, "min": 25.0, "max": 40.0,
            "disagreements": 0, "load_average": {"start": [0.1, 0.1, 0.1], "end": [0.2, 0.1, 0.1]},
            "versions": {"python": "3.11", "torch": "2.2.2"}, "data_sha256": DATA_SHA,
            "ms": [27.5] * 100}
    base.update(over)
    return base


# ---- the summary -----------------------------------------------------------------------------------------

def test_summary_of_one_to_a_hundred_milliseconds():
    s = lat.summarise([float(i) for i in range(1, 101)])
    assert s["median"] == 50.5
    assert s["p95"] == pytest.approx(95.05)       # numpy's linear interpolation, the definition meridian.time_calls uses
    assert (s["min"], s["max"], s["mean"]) == (1.0, 100.0, 50.5)


def test_summary_agrees_with_meridian_time_calls():
    ms = list(np.random.default_rng(1).uniform(20, 40, 100))
    ref = m.time_calls(lambda x: None, [0] * 5, warmup=0)    # only to confirm the keys exist
    assert {"median_ms", "p95_ms"} <= set(ref)
    s = lat.summarise(ms)
    assert s["median"] == float(np.median(ms)) and s["p95"] == float(np.percentile(ms, 95))


def test_summary_of_one_value_is_that_value():
    s = lat.summarise([12.5])
    assert s["median"] == s["p95"] == s["min"] == s["max"] == 12.5


@pytest.mark.parametrize("bad", [[], [1.0, float("nan")], [1.0, float("inf")], [1.0, -0.5], [0.0]])
def test_summary_refuses_empty_nonfinite_and_nonpositive_times(bad):
    with pytest.raises(ValueError):
        lat.summarise(bad)


# ---- which messages --------------------------------------------------------------------------------------

def test_pick_takes_every_second_of_the_200_test_messages():
    test = _test_rows()
    assert len(test) == 200
    picked = lat.pick_messages(test, 100)
    assert len(picked) == 100
    assert [r["id"] for r in picked] == [r["id"] for r in test[0::2]]


def test_pick_all_of_them_when_n_equals_the_number_of_rows():
    test = _test_rows()
    assert [r["id"] for r in lat.pick_messages(test, 200)] == [r["id"] for r in test]


@pytest.mark.parametrize("n", [0, -1, 201])
def test_pick_refuses_a_count_outside_the_test_split(n):
    with pytest.raises(ValueError, match="between 1 and 200"):
        lat.pick_messages(_test_rows(), n)


def test_pick_refuses_rows_that_are_not_test_rows():
    with pytest.raises(ValueError, match="test"):
        lat.pick_messages(_rows(), 100)


# ---- the timing loop -------------------------------------------------------------------------------------

class Clock:
    """A fake clock: each call to `step` moves it on by a chosen number of seconds."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _timed(texts, durations, **kw):
    clock, calls = Clock(), []
    it = iter(durations)

    def fn(text):
        calls.append(text)
        clock.t += next(it)
        return np.eye(8)[len(calls) % 8]

    lines = []
    out = lat.time_each(fn, texts, say=lines.append, clock=clock, **kw)
    return out, calls, lines


def test_time_each_warms_up_untimed_and_times_every_message_in_milliseconds():
    texts = [f"m{i}" for i in range(20)]
    durations = [5.0] * 3 + [0.001 * (i + 1) for i in range(20)]      # 3 warm-up calls, then 1 ms, 2 ms, ... 20 ms
    out, calls, lines = _timed(texts, durations, every=10, warmup=3)
    assert calls[:3] == texts[:3] and len(calls) == 23                # warm-up uses the first messages, then all 20
    assert out["ms"] == pytest.approx([float(i + 1) for i in range(20)])
    assert out["logits"].shape == (20, 8)


def test_time_each_prints_one_line_per_ten_with_the_count_and_the_running_median():
    texts = [f"m{i}" for i in range(30)]
    out, _, lines = _timed(texts, [0.0] * 3 + [0.02] * 30, every=10, warmup=3)
    assert len(lines) == 3
    assert [re.search(r"(\d+)/30", l).group(1) for l in lines] == ["10", "20", "30"]
    assert all("median 20.0 ms" in l and "p95 20.0 ms" in l for l in lines)


def test_time_each_counts_disagreements_against_the_expected_labels():
    texts = [f"m{i}" for i in range(10)]
    # fn returns eye(8)[len(calls) % 8]; with warmup 1, message i is the (i+2)th call
    expected = [(i + 2) % 8 for i in range(10)]
    out, _, lines = _timed(texts, [0.001] * 11, every=10, warmup=1, expected=expected)
    assert out["wrong"] == 0 and "disagreements 0" in lines[-1]
    expected[4] = (expected[4] + 1) % 8
    out, _, lines = _timed(texts, [0.001] * 11, every=10, warmup=1, expected=expected)
    assert out["wrong"] == 1 and "disagreements 1" in lines[-1]


def test_time_each_prints_a_last_line_when_the_count_is_not_a_multiple_of_ten():
    out, _, lines = _timed([f"m{i}" for i in range(25)], [0.001] * 28, every=10, warmup=3)
    assert [re.search(r"(\d+)/25", l).group(1) for l in lines] == ["10", "20", "25"]


def test_time_each_refuses_no_messages_and_more_warmup_than_messages():
    with pytest.raises(ValueError, match="no messages"):
        lat.time_each(lambda t: np.zeros(8), [], say=print)
    with pytest.raises(ValueError, match="warm-up"):
        lat.time_each(lambda t: np.zeros(8), ["a", "b"], warmup=3, say=print)


def test_time_each_lets_a_model_error_through():
    def boom(text):
        raise RuntimeError("empty input")
    with pytest.raises(RuntimeError, match="empty input"):
        lat.time_each(boom, ["a"] * 5, warmup=1, say=print)


# ---- threads ---------------------------------------------------------------------------------------------

def test_set_threads_sets_and_reports_the_thread_count():
    torch = pytest.importorskip("torch")
    before = torch.get_num_threads()
    try:
        assert lat.set_threads(1) == 1 and torch.get_num_threads() == 1
    finally:
        torch.set_num_threads(before)


def test_set_threads_refuses_more_threads_than_logical_cores(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setattr(lat.os, "cpu_count", lambda: 2)
    with pytest.raises(RuntimeError, match="4 threads.*2 logical"):
        lat.set_threads(4)


@pytest.mark.parametrize("n", [0, -3])
def test_set_threads_refuses_a_nonpositive_count(n):
    with pytest.raises(ValueError, match="at least 1"):
        lat.set_threads(n)


# ---- the record ------------------------------------------------------------------------------------------

def test_build_record_carries_the_fields_the_acceptance_names():
    ms = [20.0 + i * 0.1 for i in range(100)]
    rec = lat.build_record(ms, model="bge", tag="mac", machine="X", threads=4, dtype="float32", wrong=0,
                           load={"start": [1, 1, 1], "end": [1, 1, 1]}, versions={"torch": "2"}, data_sha=DATA_SHA,
                           warmup=3, date="2026-12-10T00:00:00+00:00")
    for key in REQUIRED + ["selection", "scope", "percentile", "ms", "disagreements", "data_sha256", "load_average"]:
        assert key in rec, key
    assert rec["batch_size"] == 1 and rec["messages"] == 100 and rec["ms"] == ms
    assert rec["median"] == float(np.median(ms)) and rec["p95"] == float(np.percentile(ms, 95))
    json.dumps(rec)


@pytest.mark.parametrize("tag", ["", "Mac", "my mac", "a/b", "x" * 41])
def test_build_record_refuses_a_tag_that_is_not_a_short_lowercase_word(tag):
    with pytest.raises(ValueError, match="tag"):
        lat.build_record([1.0] * 10, model="bge", tag=tag, machine="X", threads=4, dtype="float32", wrong=0,
                         load={}, versions={}, data_sha=DATA_SHA, warmup=3, date="d")


def test_build_record_refuses_a_model_that_is_not_bge_or_qwen():
    with pytest.raises(ValueError, match="model"):
        lat.build_record([1.0] * 10, model="gpt", tag="mac", machine="X", threads=4, dtype="float32", wrong=0,
                         load={}, versions={}, data_sha=DATA_SHA, warmup=3, date="d")


def test_build_record_refuses_label_disagreements():
    with pytest.raises(RuntimeError, match="3 of 10"):
        lat.build_record([1.0] * 10, model="bge", tag="mac", machine="X", threads=4, dtype="float32", wrong=3,
                         load={}, versions={}, data_sha=DATA_SHA, warmup=3, date="d")


# ---- the merge into results.json -------------------------------------------------------------------------

@pytest.fixture()
def results_copy(tmp_path):
    """A copy of the real results file as it was before task 2.7 merged anything: the real file's `latency_ms` is left out."""
    path = tmp_path / "results.json"
    real = json.loads((BGE / "results.json").read_text())
    path.write_text(json.dumps({k: v for k, v in real.items() if k != "latency_ms"}, indent=2) + "\n")
    return path


def _strip(results: dict) -> dict:
    return {k: v for k, v in results.items() if k != "latency_ms"}


def test_merge_adds_latency_ms_and_leaves_every_other_key_alone(results_copy):
    before = json.loads(results_copy.read_text())
    lat.merge_records(results_copy, [_fake_record()])
    after = json.loads(results_copy.read_text())
    assert _strip(after) == _strip(before)
    assert list(after)[: len(_strip(before))] == list(_strip(before))          # key order is kept
    block = after["latency_ms"]["mac"]
    for key in REQUIRED:
        assert key in block
    assert "ms" not in block and "task" not in block                           # the raw times stay in the record file
    assert block["median"] == 27.5 and block["p95"] == 31.0


def test_merge_two_machines_keeps_both_and_a_second_merge_changes_nothing(results_copy):
    lat.merge_records(results_copy, [_fake_record(), _fake_record(tag="hetzner", median=60.0, p95=70.0)])
    first = results_copy.read_text()
    assert set(json.loads(first)["latency_ms"]) == {"mac", "hetzner"}
    lat.merge_records(results_copy, [_fake_record(), _fake_record(tag="hetzner", median=60.0, p95=70.0)])
    assert results_copy.read_text() == first


def test_merge_replaces_the_entry_of_the_same_tag(results_copy):
    lat.merge_records(results_copy, [_fake_record()])
    lat.merge_records(results_copy, [_fake_record(median=30.0, p95=33.0)])
    block = json.loads(results_copy.read_text())["latency_ms"]
    assert list(block) == ["mac"] and block["mac"]["median"] == 30.0


def test_merge_refuses_a_record_made_on_other_data_and_writes_nothing(results_copy):
    before = results_copy.read_text()
    with pytest.raises(ValueError, match="data"):
        lat.merge_records(results_copy, [_fake_record(data_sha256="0" * 64)])
    assert results_copy.read_text() == before


@pytest.mark.parametrize("missing", REQUIRED + ["data_sha256", "tag"])
def test_merge_names_the_missing_field(results_copy, missing):
    rec = _fake_record()
    del rec[missing]
    before = results_copy.read_text()
    with pytest.raises(ValueError, match=missing):
        lat.merge_records(results_copy, [rec])
    assert results_copy.read_text() == before


@pytest.mark.parametrize("change", [{"median": 0.0}, {"median": float("nan")}, {"p95": 10.0}, {"threads": 0},
                                    {"batch_size": 4}])
def test_merge_refuses_a_record_that_contradicts_itself(results_copy, change):
    before = results_copy.read_text()
    with pytest.raises(ValueError):
        lat.merge_records(results_copy, [_fake_record(**change)])
    assert results_copy.read_text() == before


def test_merge_refuses_a_missing_results_file_and_an_empty_list(tmp_path, results_copy):
    with pytest.raises(FileNotFoundError):
        lat.merge_records(tmp_path / "nope.json", [_fake_record()])
    with pytest.raises(ValueError, match="no records"):
        lat.merge_records(results_copy, [])


def test_merge_leaves_no_temporary_file_behind(results_copy):
    lat.merge_records(results_copy, [_fake_record()])
    assert sorted(p.name for p in results_copy.parent.iterdir()) == ["results.json"]


# ---- the command line ------------------------------------------------------------------------------------

def _fake_loader(kind, directory):
    order = {r["id"]: m.ROUTE_ID[p["pred"]] for r, p in zip(_test_rows(), json.loads((BGE / "test_predictions.json").read_text()))}
    by_text = {r["text"]: order[r["id"]] for r in _test_rows()}

    def fn(text):
        out = np.zeros(8)
        out[by_text[text]] = 5.0
        return out
    return fn, {"dtype": "float32", "versions": {"python": "3.11", "torch": "x"}}


def test_measure_writes_a_record_and_one_flushed_line_per_ten(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(lat, "load_model", _fake_loader)
    monkeypatch.setattr(lat, "set_threads", lambda n: n)
    d = tmp_path / "model"
    d.mkdir()
    out = tmp_path / "rec.json"
    code = lat.main(["measure", "--model", "bge", "--dir", str(d), "--tag", "mac", "--out", str(out),
                     "--predictions", str(BGE / "test_predictions.json")])
    assert code == 0
    rec = json.loads(out.read_text())
    assert rec["messages"] == 100 and len(rec["ms"]) == 100 and rec["threads"] == 4 and rec["disagreements"] == 0
    assert rec["data_sha256"] == DATA_SHA and rec["tag"] == "mac" and rec["model"] == "bge"
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith("latency ")]
    assert [int(re.search(r"(\d+)/100", l).group(1)) for l in lines] == list(range(10, 101, 10))


def test_measure_fails_cleanly_when_the_model_directory_is_missing(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(lat, "set_threads", lambda n: n)
    code = lat.main(["measure", "--model", "bge", "--dir", str(tmp_path / "gone"), "--tag", "mac",
                     "--out", str(tmp_path / "r.json")])
    assert code == 1
    assert "gone" in capsys.readouterr().err and not (tmp_path / "r.json").exists()


def test_measure_fails_cleanly_when_the_data_does_not_match_the_manifest(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(lat, "load_model", _fake_loader)
    monkeypatch.setattr(lat, "set_threads", lambda n: n)
    rows = tmp_path / "meridian_triage.jsonl"
    rows.write_text(ROWS.read_text() + "\n")
    d = tmp_path / "model"
    d.mkdir()
    code = lat.main(["measure", "--model", "bge", "--dir", str(d), "--tag", "mac", "--rows", str(rows),
                     "--out", str(tmp_path / "r.json")])
    assert code == 1 and "manifest" in capsys.readouterr().err and not (tmp_path / "r.json").exists()


def test_measure_refuses_a_model_whose_labels_differ_from_the_stored_predictions(tmp_path, capsys, monkeypatch):
    def wrong_loader(kind, directory):
        fn, info = _fake_loader(kind, directory)
        return (lambda text: np.roll(fn(text), 1)), info
    monkeypatch.setattr(lat, "load_model", wrong_loader)
    monkeypatch.setattr(lat, "set_threads", lambda n: n)
    d = tmp_path / "model"
    d.mkdir()
    code = lat.main(["measure", "--model", "bge", "--dir", str(d), "--tag", "mac", "--out", str(tmp_path / "r.json"),
                     "--predictions", str(BGE / "test_predictions.json")])
    assert code == 1 and "of 100" in capsys.readouterr().err and not (tmp_path / "r.json").exists()


def test_main_rejects_an_unknown_model_and_a_missing_command():
    with pytest.raises(SystemExit) as e:
        lat.main(["measure", "--model", "gpt", "--tag", "mac"])
    assert e.value.code == 2
    with pytest.raises(SystemExit) as e:
        lat.main([])
    assert e.value.code == 2


def test_merge_command_writes_the_block_and_names_the_records_it_used(tmp_path, capsys, results_copy):
    rec = tmp_path / "latency_mac.json"
    rec.write_text(json.dumps(_fake_record()))
    code = lat.main(["merge", "--results", str(results_copy), "--record", str(rec)])
    assert code == 0 and "mac" in capsys.readouterr().out
    assert json.loads(results_copy.read_text())["latency_ms"]["mac"]["median"] == 27.5


def test_merge_command_fails_cleanly_on_a_record_that_is_not_json(tmp_path, capsys, results_copy):
    rec = tmp_path / "bad.json"
    rec.write_text("{not json")
    before = results_copy.read_text()
    assert lat.main(["merge", "--results", str(results_copy), "--record", str(rec)]) == 1
    assert "bad.json" in capsys.readouterr().err and results_copy.read_text() == before


# ---- the real runs (written by the runs of task 2.7) -----------------------------------------------------

REAL = [("bge", "mac", BGE), ("bge", "hetzner", BGE), ("qwen", "hetzner", QWEN)]


def _log(directory, tag):
    return (directory / f"latency_{tag}.log").read_text()


def _record(directory, tag):
    return json.loads((directory / f"latency_{tag}.json").read_text())


@pytest.mark.parametrize("model,tag,directory", REAL)
def test_real_log_has_one_flushed_line_per_ten_messages_up_to_100(model, tag, directory):
    lines = [l for l in _log(directory, tag).splitlines() if l.startswith("latency ")]
    assert [int(re.search(r"(\d+)/100", l).group(1)) for l in lines] == list(range(10, 101, 10))
    assert all("median" in l and "p95" in l and "disagreements 0" in l for l in lines)


@pytest.mark.parametrize("model,tag,directory", REAL)
def test_real_record_is_100_single_message_calls_at_four_threads_with_no_label_disagreement(model, tag, directory):
    rec = _record(directory, tag)
    assert (rec["model"], rec["tag"]) == (model, tag)
    assert rec["messages"] == len(rec["ms"]) == 100 and rec["batch_size"] == 1
    assert rec["threads"] == 4 and rec["dtype"] == "float32" and rec["disagreements"] == 0
    assert rec["data_sha256"] == DATA_SHA
    assert rec["median"] == float(np.median(rec["ms"])) and rec["p95"] == float(np.percentile(rec["ms"], 95))
    assert 0 < rec["median"] <= rec["p95"] <= rec["max"]


@pytest.mark.parametrize("model,tag,directory", REAL)
def test_real_results_json_carries_the_record_summary(model, tag, directory):
    block = json.loads((directory / "results.json").read_text())["latency_ms"][tag]
    rec = _record(directory, tag)
    for key in REQUIRED:
        assert block[key] == rec[key], key
    assert "ms" not in block
    assert block["machine"] and re.search(r"\d+ logical cores", block["machine"])


def test_real_results_json_has_exactly_the_machines_the_plan_names():
    assert set(json.loads((BGE / "results.json").read_text())["latency_ms"]) == {"mac", "hetzner"}
    assert set(json.loads((QWEN / "results.json").read_text())["latency_ms"]) == {"hetzner"}


def test_real_hetzner_runs_were_on_hetzner_and_the_mac_run_on_the_mac():
    assert "Darwin" in _record(BGE, "mac")["machine"]
    assert "Linux" in _record(BGE, "hetzner")["machine"] and "Linux" in _record(QWEN, "hetzner")["machine"]


def test_real_logs_and_records_hold_no_local_path_and_no_token():
    for _, tag, directory in REAL:
        for text in (_log(directory, tag), (directory / f"latency_{tag}.json").read_text()):
            assert not re.search(r"/Users/|/root/|/home/|hf_[A-Za-z0-9]{30,}|HF_TOKEN", text)


def test_real_model_a_is_slower_than_model_b_on_the_same_machine():
    a = _record(QWEN, "hetzner")["median"]
    b = _record(BGE, "hetzner")["median"]
    assert a > 5 * b
