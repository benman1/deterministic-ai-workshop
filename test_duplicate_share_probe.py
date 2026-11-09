"""Tests for data/results/23_duplicate_share/probe.py: the duplicate share of Banking77 and Meridian.

Every test that runs the probe uses made-up files in a temporary directory. None reads a real
Meridian test-split row: the real counts are checked here only for internal consistency (the
numbers agree with each other and with the formulas), never by opening the test texts again.
The Banking77 numbers are recomputed from the cache by an independent oracle, and that test
is skipped when the cache (data/cache/, which git ignores) is not on this machine.
"""
import collections
import csv
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

import meridian as M

ROOT = Path(__file__).parent
DIR = ROOT / "data" / "results" / "23_duplicate_share"
PROBE = DIR / "probe.py"
RESULTS = DIR / "results.json"
README = DIR / "README.md"
BANKING = ROOT / "data" / "cache" / "banking77"
MERIDIAN = ROOT / "data" / "meridian_triage.jsonl"
MARK = "SECRETMESSAGETEXT"  # appears in every made-up message; it must never reach a file or the terminal

ENTRIES = ["banking77_train", "banking77_test", "meridian_all", "meridian_test"]
BRITISH = re.compile(
    r"\b(?:generalis|normalis|optimis|recognis|summaris|organis)(?:e|es|ed|ing|ation)\b|"
    r"behaviour|colour|labelled|favour|\banalyse|\bcentre\b|\bprogramme\b",
    re.IGNORECASE,
)


def load_probe():
    spec = importlib.util.spec_from_file_location("duplicate_share_probe", PROBE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def probe():
    return load_probe()


# ---------- made-up files ----------

def write_banking(dirpath, train, test):
    dirpath.mkdir(parents=True, exist_ok=True)
    for name, texts in (("train", train), ("test", test)):
        with open(dirpath / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["text", "category"])
            w.writerows([[t, "c"] for t in texts])
    return dirpath


def write_meridian(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def mrow(i, text, split):
    return {"id": f"x-{i}", "text": text, "split": split, "label": "baggage_claim", "scenario": "s01"}


@pytest.fixture
def made_up(tmp_path):
    banking = write_banking(
        tmp_path / "banking77",
        train=[f"{MARK} card one", f"{MARK} Card ONE?", f"{MARK} card two", f"{MARK} card three"],  # 1 repeat in 4
        test=[f"{MARK} card two.", f"{MARK} card nine", f"{MARK}  CARD   TWO", f"{MARK} card nine!"],  # 2 repeats in 4; 2 of 4 in train
    )
    meridian = write_meridian(tmp_path / "m.jsonl", [
        mrow(1, f"{MARK} where is my bag", "train"),
        mrow(2, f"{MARK} Where is my bag?", "train"),     # repeat of row 1 inside train
        mrow(3, f"{MARK} change my seat", "calibration"),
        mrow(4, f"{MARK} change my seat", "test"),        # repeat across splits: counted in "all", not in "test alone"
        mrow(5, f"{MARK} refund please", "test"),
        mrow(6, f"{MARK} REFUND please!", "test"),        # repeat inside test
    ])
    return banking, meridian


# ---------- entry ----------

def test_entry_has_the_four_fields_and_the_repo_wilson_interval(probe):
    e = probe.entry(["a", "A.", "b", "c", "c"])
    assert (e["n"], e["duplicates"]) == (5, 2)
    assert e["share"] == pytest.approx(0.4)
    assert e["wilson"] == pytest.approx(list(M.wilson(2, 5)))
    assert isinstance(e["wilson"], list) and all(type(x) is float for x in e["wilson"])


def test_entry_of_an_empty_list_has_no_share_and_does_not_divide_by_zero(probe):
    e = probe.entry([])
    assert (e["n"], e["duplicates"]) == (0, 0)
    assert e["share"] is None and e["wilson"] is None


def test_entry_with_no_repeats_has_a_zero_share_and_an_interval_inside_zero_and_one(probe):
    e = probe.entry([f"message {i}" for i in range(50)])
    assert e["duplicates"] == 0 and e["share"] == 0.0
    lo, hi = e["wilson"]
    assert lo == 0.0 and 0.0 < hi < 1.0


def test_entry_of_identical_messages_caps_the_interval_at_one(probe):
    e = probe.entry(["same"] * 1000)
    assert e["duplicates"] == 999
    assert 0.0 <= e["wilson"][0] <= e["share"] <= e["wilson"][1] <= 1.0


# ---------- count_in_reference ----------

def test_count_in_reference_normalizes_both_sides(probe):
    reference = ["Where is my card?", "other"]
    assert probe.count_in_reference(["  WHERE   is my card ", "where is my card.", "new one"], reference) == 2


def test_count_in_reference_counts_every_matching_row_not_every_distinct_text(probe):
    assert probe.count_in_reference(["a", "a", "A!", "b"], ["a"]) == 3


def test_count_in_reference_with_empty_sides(probe):
    assert probe.count_in_reference([], ["a"]) == 0
    assert probe.count_in_reference(["a"], []) == 0


def test_count_in_reference_does_not_count_a_near_match(probe):
    assert probe.count_in_reference(["where is my cards"], ["where is my card"]) == 0


# ---------- run on made-up files ----------

def test_run_gives_one_entry_per_file_with_the_four_fields(probe, made_up):
    banking, meridian = made_up
    out = probe.run(banking, meridian)
    assert list(out["files"]) == ENTRIES
    for name in ENTRIES:
        e = out["files"][name]
        assert {"n", "duplicates", "share", "wilson"} <= set(e), name
        assert e["share"] == pytest.approx(e["duplicates"] / e["n"])
        assert e["wilson"] == pytest.approx(list(M.wilson(e["duplicates"], e["n"])))


def test_run_counts_on_made_up_files(probe, made_up):
    banking, meridian = made_up
    files = probe.run(banking, meridian)["files"]
    assert (files["banking77_train"]["n"], files["banking77_train"]["duplicates"]) == (4, 1)
    assert (files["banking77_test"]["n"], files["banking77_test"]["duplicates"]) == (4, 2)
    assert (files["meridian_all"]["n"], files["meridian_all"]["duplicates"]) == (6, 3)
    assert (files["meridian_test"]["n"], files["meridian_test"]["duplicates"]) == (3, 1)


def test_run_counts_banking_test_messages_that_appear_in_train(probe, made_up):
    banking, meridian = made_up
    t = probe.run(banking, meridian)["banking77_test_in_train"]
    assert (t["n"], t["in_train"]) == (4, 2)         # "card two." and "CARD   TWO"
    assert t["share"] == pytest.approx(0.5)
    assert t["wilson"] == pytest.approx(list(M.wilson(2, 4)))


def test_run_meridian_test_alone_uses_only_the_test_rows(probe, made_up):
    banking, meridian = made_up
    files = probe.run(banking, meridian)["files"]
    # rows 4, 5 and 6 carry split "test": three rows. Row 4 repeats row 3 (calibration), which the
    # test split alone cannot see, so the only repeat inside the test split is row 6 of row 5.
    assert files["meridian_test"]["n"] == 3
    assert files["meridian_test"]["duplicates"] == 1
    assert files["meridian_all"]["duplicates"] == 3   # the whole file also sees the cross-split repeat


def test_run_records_the_source_hash_so_a_reader_can_tell_which_file_was_counted(probe, made_up):
    banking, meridian = made_up
    files = probe.run(banking, meridian)["files"]
    assert files["meridian_all"]["sha256"] == hashlib.sha256(meridian.read_bytes()).hexdigest()
    assert files["banking77_train"]["sha256"] == hashlib.sha256((banking / "train.csv").read_bytes()).hexdigest()


def test_run_records_the_right_source_hash_split_and_note_for_every_entry(probe, made_up):
    banking, meridian = made_up
    out = probe.run(banking, meridian)
    f = out["files"]
    expected_file = {"banking77_train": banking / "train.csv", "banking77_test": banking / "test.csv",
                     "meridian_all": meridian, "meridian_test": meridian}
    for name, path in expected_file.items():
        assert f[name]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest(), name
        assert f[name]["source"] == str(path.resolve()), name        # outside the repo: the full path
        assert f[name]["column"] == "text", name
    assert (f["meridian_all"]["split"], f["meridian_test"]["split"]) == ("all", "test")
    assert "split" not in f["banking77_train"] and "split" not in f["banking77_test"]
    assert "crowd" in f["banking77_test"]["kind"] and "generated" in f["meridian_test"]["kind"]
    assert "independent" in out["interval"] and "Wilson" in out["interval"]
    assert "lowercase" in out["normalization"] and "punctuation" in out["normalization"]


def test_run_takes_n_for_the_test_in_train_count_from_the_test_file(probe, tmp_path):
    banking = write_banking(tmp_path / "b", train=["a", "b", "c"], test=["a", "x", "y", "z", "A!"])
    meridian = write_meridian(tmp_path / "m.jsonl", [mrow(1, "q", "test")])
    out = probe.run(banking, meridian)
    assert out["banking77_test_in_train"]["n"] == 5 == out["files"]["banking77_test"]["n"]
    assert out["banking77_test_in_train"]["in_train"] == 2     # "a" and "A!"
    assert out["files"]["banking77_train"]["n"] == 3


def test_an_empty_banking_test_file_gives_null_test_in_train_not_a_crash(probe, tmp_path):
    banking = write_banking(tmp_path / "b", train=["a"], test=[])
    meridian = write_meridian(tmp_path / "m.jsonl", [mrow(1, "q", "test")])
    t = probe.run(banking, meridian)["banking77_test_in_train"]
    assert (t["n"], t["in_train"]) == (0, 0) and t["share"] is None and t["wilson"] is None


def test_run_output_holds_no_message_text(probe, made_up):
    banking, meridian = made_up
    assert MARK not in json.dumps(probe.run(banking, meridian))


def test_run_is_deterministic(probe, made_up):
    banking, meridian = made_up
    assert json.dumps(probe.run(banking, meridian), sort_keys=True) == json.dumps(probe.run(banking, meridian), sort_keys=True)


def test_blank_cells_count_as_one_message_and_do_not_crash(probe, tmp_path):
    banking = write_banking(tmp_path / "b", train=["a", "", ""], test=[""])
    meridian = write_meridian(tmp_path / "m.jsonl", [mrow(1, "", "test")])
    out = probe.run(banking, meridian)
    assert out["files"]["banking77_train"]["duplicates"] == 1
    assert out["banking77_test_in_train"]["in_train"] == 1   # a blank test message matches a blank train message


def test_an_empty_split_gives_a_null_entry_not_a_crash(probe, tmp_path):
    banking = write_banking(tmp_path / "b", train=["a"], test=["b"])
    meridian = write_meridian(tmp_path / "m.jsonl", [mrow(1, "x", "train")])   # no test rows at all
    e = probe.run(banking, meridian)["files"]["meridian_test"]
    assert (e["n"], e["duplicates"]) == (0, 0) and e["share"] is None and e["wilson"] is None


def test_meridian_blank_lines_are_skipped(probe, tmp_path):
    banking = write_banking(tmp_path / "b", train=["a"], test=["b"])
    m = tmp_path / "m.jsonl"
    m.write_text('\n{"text": "a", "split": "test"}\n\n   \n{"text": "A", "split": "test"}\n\n')
    files = probe.run(banking, m)["files"]
    assert (files["meridian_all"]["n"], files["meridian_all"]["duplicates"]) == (2, 1)


# ---------- failure cases ----------

def test_missing_banking_file_names_the_file_and_says_the_cache_is_not_in_git(probe, tmp_path):
    meridian = write_meridian(tmp_path / "m.jsonl", [mrow(1, "x", "train")])
    with pytest.raises(probe.InputError) as e:
        probe.run(tmp_path / "nowhere", meridian)
    msg = str(e.value)
    assert "train.csv" in msg and "nowhere" in msg and "data/cache" in msg


def test_missing_meridian_file_names_it(probe, made_up, tmp_path):
    banking, _ = made_up
    with pytest.raises(probe.InputError, match="nope.jsonl"):
        probe.run(banking, tmp_path / "nope.jsonl")


def test_meridian_row_without_text_or_split_names_the_line(probe, tmp_path):
    banking = write_banking(tmp_path / "b", train=["a"], test=["b"])
    bad_text = tmp_path / "t.jsonl"
    bad_text.write_text('{"split": "train", "text": "ok"}\n{"split": "train"}\n')
    with pytest.raises(probe.InputError, match="line 2.*text"):
        probe.run(banking, bad_text)
    bad_split = tmp_path / "s.jsonl"
    bad_split.write_text('{"text": "ok"}\n')
    with pytest.raises(probe.InputError, match="line 1.*split"):
        probe.run(banking, bad_split)


def test_meridian_bad_json_and_non_string_text_name_the_line(probe, tmp_path):
    banking = write_banking(tmp_path / "b", train=["a"], test=["b"])
    bad = tmp_path / "j.jsonl"
    bad.write_text('{"text": "a", "split": "train"}\n{oops\n')
    with pytest.raises(probe.InputError, match="line 2"):
        probe.run(banking, bad)
    num = tmp_path / "n.jsonl"
    num.write_text('{"text": 5, "split": "train"}\n')
    with pytest.raises(probe.InputError, match="line 1"):
        probe.run(banking, num)


def test_banking_file_without_the_text_column_fails_clearly(probe, tmp_path):
    d = tmp_path / "b"
    d.mkdir()
    (d / "train.csv").write_text("body,category\nx,c\n")
    (d / "test.csv").write_text("text,category\nx,c\n")
    meridian = write_meridian(tmp_path / "m.jsonl", [mrow(1, "x", "train")])
    with pytest.raises(probe.InputError, match="text"):
        probe.run(d, meridian)


# ---------- command line ----------

def run_cli(*args):
    return subprocess.run([sys.executable, str(PROBE), *args], capture_output=True, text=True, cwd="/")


def test_cli_writes_results_json_and_prints_no_message_text(made_up, tmp_path):
    banking, meridian = made_up
    out = tmp_path / "results.json"
    p = run_cli("--banking-dir", str(banking), "--meridian", str(meridian), "--out", str(out))
    assert p.returncode == 0, p.stderr
    data = json.loads(out.read_text())
    assert list(data["files"]) == ENTRIES
    assert MARK not in p.stdout and MARK not in p.stderr and MARK not in out.read_text()
    assert "banking77_train" in p.stdout            # one printed line per file, with its numbers


def test_cli_with_a_missing_cache_exits_1_with_a_message_and_writes_nothing(made_up, tmp_path):
    _, meridian = made_up
    out = tmp_path / "results.json"
    p = run_cli("--banking-dir", str(tmp_path / "nowhere"), "--meridian", str(meridian), "--out", str(out))
    assert p.returncode == 1
    assert p.stderr.startswith("error:") and "train.csv" in p.stderr and "Traceback" not in p.stderr
    assert p.stdout == "" and not out.exists()


def test_cli_does_not_leave_a_half_written_results_file(made_up, tmp_path):
    banking, _ = made_up
    out = tmp_path / "results.json"
    p = run_cli("--banking-dir", str(banking), "--meridian", str(tmp_path / "gone.jsonl"), "--out", str(out))
    assert p.returncode == 1 and not out.exists()


def test_cli_rejects_an_unknown_argument_with_usage(tmp_path):
    p = run_cli("--nonsense")
    assert p.returncode == 2 and "usage" in p.stderr.lower()


def test_probe_imports_no_model_library():
    assert "import torch" not in PROBE.read_text() and "transformers" not in PROBE.read_text()
    p = subprocess.run(
        [sys.executable, "-c",
         "import importlib.util,sys;"
         f"s=importlib.util.spec_from_file_location('p',{str(PROBE)!r});m=importlib.util.module_from_spec(s);s.loader.exec_module(m);"
         "print('torch' in sys.modules, 'transformers' in sys.modules, 'sentence_transformers' in sys.modules)"],
        capture_output=True, text=True, cwd="/",
    )
    assert p.stdout.strip() == "False False False", p.stderr


# ---------- the committed results.json ----------

@pytest.fixture(scope="module")
def results():
    assert RESULTS.exists(), "run data/results/23_duplicate_share/probe.py first"
    return json.loads(RESULTS.read_text())


def test_results_has_one_entry_per_file_with_the_four_fields(results):
    assert list(results["files"]) == ENTRIES
    for name in ENTRIES:
        e = results["files"][name]
        assert {"n", "duplicates", "share", "wilson", "source", "sha256"} <= set(e), name
        assert e["n"] > 0 and 0 <= e["duplicates"] < e["n"], name
        assert e["share"] == pytest.approx(e["duplicates"] / e["n"]), name
        lo, hi = e["wilson"]
        assert 0.0 <= lo <= e["share"] <= hi <= 1.0, name
        assert (lo, hi) == pytest.approx(M.wilson(e["duplicates"], e["n"])), name


def test_results_meridian_entries_agree_with_the_data_file_without_reading_texts(results):
    rows = [json.loads(line) for line in MERIDIAN.read_text().splitlines()]
    n_test = sum(r["split"] == "test" for r in rows)
    assert results["files"]["meridian_all"]["n"] == len(rows) == 1200
    assert results["files"]["meridian_test"]["n"] == n_test == 200
    assert results["files"]["meridian_all"]["sha256"] == hashlib.sha256(MERIDIAN.read_bytes()).hexdigest()
    # the test split is a subset of the file, so it cannot hold more repeats than the whole file
    assert results["files"]["meridian_test"]["duplicates"] <= results["files"]["meridian_all"]["duplicates"]


def test_results_sources_are_repo_relative_paths(results):
    assert results["files"]["banking77_train"]["source"] == "data/cache/banking77/train.csv"
    assert results["files"]["banking77_test"]["source"] == "data/cache/banking77/test.csv"
    assert results["files"]["meridian_all"]["source"] == results["files"]["meridian_test"]["source"] == "data/meridian_triage.jsonl"
    assert (results["files"]["meridian_all"]["split"], results["files"]["meridian_test"]["split"]) == ("all", "test")


def test_results_banking_test_in_train_is_consistent(results):
    t = results["banking77_test_in_train"]
    assert t["n"] == results["files"]["banking77_test"]["n"]
    assert 0 <= t["in_train"] <= t["n"]
    assert t["share"] == pytest.approx(t["in_train"] / t["n"])
    assert tuple(t["wilson"]) == pytest.approx(M.wilson(t["in_train"], t["n"]))


def test_results_state_what_is_counted_and_that_the_interval_assumes_independence(results):
    assert "lowercase" in results["normalization"] and "punctuation" in results["normalization"]
    assert "independent" in results["interval"]
    assert "crowd" in results["files"]["banking77_train"]["kind"].lower()
    assert "production" in results["files"]["banking77_train"]["kind"].lower()


needs_cache = pytest.mark.skipif(
    not (BANKING / "train.csv").exists() or not (BANKING / "test.csv").exists(),
    reason="data/cache/banking77 is not on this machine (git ignores data/cache/)",
)


def oracle_key(text):
    """An independent normalizer: regex, not the module's unicodedata loop."""
    return " ".join(re.sub(r"^[\W_]+|[\W_]+$", "", text.lower()).split())


def read_text_column(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [r["text"] for r in csv.DictReader(f)]


@needs_cache
def test_results_banking_numbers_match_an_independent_recount(results):
    train, test = read_text_column(BANKING / "train.csv"), read_text_column(BANKING / "test.csv")
    for name, texts in (("banking77_train", train), ("banking77_test", test)):
        counts = collections.Counter(oracle_key(t) for t in texts)
        assert results["files"][name]["n"] == len(texts), name
        assert results["files"][name]["duplicates"] == len(texts) - len(counts), name
    train_keys = {oracle_key(t) for t in train}
    assert results["banking77_test_in_train"]["in_train"] == sum(oracle_key(t) in train_keys for t in test)
    for name, path in (("banking77_train", "train.csv"), ("banking77_test", "test.csv")):
        assert results["files"][name]["sha256"] == hashlib.sha256((BANKING / path).read_bytes()).hexdigest(), name


# ---------- README ----------

def readme_lines():
    return [line for line in README.read_text().splitlines() if line.strip()]


def json_numbers(node, out):
    if isinstance(node, bool):
        return
    if isinstance(node, (int, float)):
        out.append(float(node))
    elif isinstance(node, dict):
        for k, v in node.items():
            if k != "sha256":
                json_numbers(v, out)
    elif isinstance(node, list):
        for v in node:
            json_numbers(v, out)


def prose_numbers(text):
    text = re.sub(r"`[^`]*`", " ", text)
    text = re.sub(r"probe 23|banking77", " ", text, flags=re.IGNORECASE)   # names, not measurements
    return [t.replace(",", "") for t in re.findall(r"\d[\d,]*(?:\.\d+)?", text)]


def test_readme_is_five_lines():
    assert README.exists()
    assert len(readme_lines()) == 5


def test_readme_says_banking77_is_crowd_written_not_production_logs(results):
    text = README.read_text().lower()
    assert "banking77" in text and "crowd-written" in text and "production logs" in text
    assert "not a prediction" in text and "example" in text


def unknown_numbers(text, results):
    """Numbers in `text` (outside code spans) that no number in `results` rounds to."""
    available = []
    json_numbers(results, available)
    bad = []
    for token in prose_numbers(text):
        decimals = len(token.split(".")[1]) if "." in token else 0
        if not any(round(v, decimals) == float(token) for v in available):
            bad.append(token)
    return bad


def test_every_readme_number_is_in_results_json(results):
    assert unknown_numbers(README.read_text(), results) == []


def test_number_checker_rejects_a_changed_share_and_a_changed_count(results):
    text = README.read_text()
    e = results["files"]["banking77_train"]
    wrong_share = text.replace(f"{e['share']:.4f}", f"{e['share'] + 0.0001:.4f}", 1)
    assert wrong_share != text and unknown_numbers(wrong_share, results) != []
    wrong_count = text.replace(f"{results['banking77_test_in_train']['in_train']} of the 3,080",
                               f"{results['banking77_test_in_train']['in_train'] + 1} of the 3,080", 1)
    assert wrong_count != text and unknown_numbers(wrong_count, results) != []


def test_number_checker_ignores_names_that_contain_digits(results):
    assert unknown_numbers("Banking77 is crowd-written. See probe 23.", results) == []


def test_readme_quotes_the_meridian_share_as_it_is(results):
    e = results["files"]["meridian_all"]
    text = README.read_text().replace(",", "")
    assert f"{e['duplicates']} of {e['n']}" in text
    assert f"{e['share']:.4f}" in text


def test_readme_has_no_dash_characters_and_no_british_spellings():
    text = README.read_text()
    assert "—" not in text and "–" not in text
    assert BRITISH.search(text) is None
