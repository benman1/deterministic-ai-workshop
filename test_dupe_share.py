"""Tests for dupe_share.py: the share of messages whose normalized text appeared earlier."""
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import pytest

import dupe_share as ds
import meridian as M

ROOT = Path(__file__).parent
SCRIPT = ROOT / "dupe_share.py"


# ---- normalize ------------------------------------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ("Where is my card?", "where is my card"),
    ("  WHERE   is my card ?? ", "where is my card"),
    ("Where\tis\nmy card", "where is my card"),     # tab, newline and no-break space collapse to one space
    ("...hello!!!", "hello"),
    ("“Hello”", "hello"),                       # curly quotes are punctuation
    ("hello…", "hello"),                             # ellipsis character
    ("hi , .", "hi"),                                     # punctuation and spaces at the end go together
    ("What?! No - really.", "what?! no - really"),        # inner punctuation stays; only the ends are stripped
    ("$50 refund", "$50 refund"),                         # a currency sign is a symbol, not punctuation
    ("", ""),
    ("   ", ""),
    ("?!.", ""),
])
def test_normalize(raw, expected):
    assert ds.normalize(raw) == expected


def test_normalize_rejects_non_string():
    with pytest.raises(TypeError):
        ds.normalize(42)


# ---- duplicate_share ------------------------------------------------------------------------

def test_empty_list_has_no_share_and_no_interval():
    r = ds.duplicate_share([])
    assert (r.duplicates, r.total) == (0, 0)
    assert r.share is None and r.wilson is None      # no division by zero, no NaN


def test_all_distinct():
    r = ds.duplicate_share(["a card", "a refund", "a visa", "a bag"])
    assert (r.duplicates, r.total, r.share) == (0, 4, 0.0)
    lo, hi = r.wilson
    assert lo == 0.0 and 0.0 < hi < 1.0


def test_all_identical_counts_every_repeat_but_not_the_first():
    r = ds.duplicate_share(["same text"] * 10)
    assert (r.duplicates, r.total) == (9, 10)
    assert r.share == pytest.approx(0.9)
    assert r.wilson == pytest.approx((0.5958436145, 0.9821242505))   # Wilson 95% interval for 9 of 10


def test_single_message_is_not_a_duplicate():
    r = ds.duplicate_share(["only one"])
    assert (r.duplicates, r.total, r.share) == (0, 1, 0.0)


def test_case_and_whitespace_variants_are_duplicates():
    variants = ["Where is my card?", "where is my card", "  WHERE   is my card ?? ", "Where\tis\nmy card."]
    r = ds.duplicate_share(variants)
    assert (r.duplicates, r.total) == (3, 4)


def test_different_words_are_not_duplicates():
    assert ds.duplicate_share(["where is my card", "where is my cards"]).duplicates == 0


def test_count_does_not_depend_on_order():
    texts = ["a", "A.", "b", "b", "c ", "C", "d"] * 3
    base = ds.duplicate_share(texts)
    for seed in range(5):
        shuffled = texts[:]
        random.Random(seed).shuffle(shuffled)
        assert ds.duplicate_share(shuffled) == base
    assert base.duplicates == len(texts) - 4          # 4 distinct normalized texts: a, b, c, d


def test_blank_messages_count_as_one_message_and_do_not_crash():
    r = ds.duplicate_share(["", "card", ""])
    assert (r.duplicates, r.total) == (1, 3)          # the second blank repeats the first
    r = ds.duplicate_share(["", "card"])
    assert (r.duplicates, r.total) == (0, 2)          # one blank is just one message
    r = ds.duplicate_share(["   ", ".", "card"])      # whitespace and bare punctuation normalize to blank
    assert (r.duplicates, r.total) == (1, 3)


@pytest.mark.parametrize("k, n", [(0, 1), (0, 50), (1, 2), (3, 3 + 1), (49, 50), (999, 1000), (0, 10003), (5000, 10003)])
def test_wilson_stays_inside_zero_and_one(k, n):
    texts = ["dup"] * (k + 1) + [f"distinct {i}" for i in range(n - k - 1)] if k < n else ["dup"] * n
    r = ds.duplicate_share(texts)
    assert (r.duplicates, r.total) == (k, n)
    lo, hi = r.wilson
    assert 0.0 <= lo <= r.share <= hi <= 1.0
    assert (lo, hi) == pytest.approx(M.wilson(k, n))  # same formula as the rest of the repo


def test_result_is_json_ready():
    r = ds.duplicate_share(["a", "a", "b"])
    out = json.dumps({"duplicates": r.duplicates, "total": r.total, "share": r.share, "wilson": r.wilson})
    assert json.loads(out)["wilson"] == pytest.approx(list(M.wilson(1, 3)))
    assert all(type(x) is float for x in r.wilson)    # plain floats, not numpy scalars


def test_accepts_a_generator_and_does_not_change_a_list():
    texts = ["B", "b", "c"]
    before = texts[:]
    assert ds.duplicate_share(t for t in texts).duplicates == 1
    assert ds.duplicate_share(texts).duplicates == 1
    assert texts == before


def test_bad_input_fails_with_a_clear_error():
    with pytest.raises(TypeError, match="item 1"):
        ds.duplicate_share(["ok", 7, "fine"])
    with pytest.raises(TypeError, match="item 0"):
        ds.duplicate_share([None])
    with pytest.raises(TypeError, match="list of texts"):
        ds.duplicate_share("a single string would be read letter by letter")
    with pytest.raises(TypeError):
        ds.duplicate_share(None)


# ---- command line ---------------------------------------------------------------------------

def write_csv(path, header, rows):
    import csv
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return path


def run_cli(*args, cwd=None):
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, cwd=cwd)


def test_cli_prints_count_total_share_and_interval(tmp_path):
    f = write_csv(tmp_path / "m.csv", ["id", "text"], [[1, "Hello?"], [2, "hello"], [3, "bye"], [4, "BYE!"], [5, "other"]])
    p = run_cli(str(f), "--column", "text", cwd=tmp_path)
    assert p.returncode == 0, p.stderr
    lo, hi = M.wilson(2, 5)
    assert "duplicates: 2" in p.stdout
    assert "messages: 5" in p.stdout
    assert "share: 0.4000" in p.stdout
    assert f"wilson_95: {lo:.4f} to {hi:.4f}" in p.stdout
    assert p.stderr == ""


def test_cli_column_defaults_to_text(tmp_path):
    f = write_csv(tmp_path / "m.csv", ["text", "label"], [["a", 1], ["a", 2]])
    p = run_cli(str(f), cwd=tmp_path)
    assert p.returncode == 0 and "duplicates: 1" in p.stdout


def test_cli_reads_jsonl(tmp_path):
    f = tmp_path / "m.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in [{"msg": "Hi"}, {"msg": "hi."}, {"msg": "yo"}]) + "\n")
    p = run_cli(str(f), "--column", "msg", cwd=tmp_path)
    assert p.returncode == 0, p.stderr
    assert "duplicates: 1" in p.stdout and "messages: 3" in p.stdout


def test_cli_jsonl_skips_blank_lines_and_reads_null_as_blank(tmp_path):
    f = tmp_path / "m.jsonl"
    f.write_text('{"text": "a"}\n\n{"text": null}\n{"text": ""}\n')
    p = run_cli(str(f), cwd=tmp_path)
    assert p.returncode == 0, p.stderr
    assert "messages: 3" in p.stdout and "duplicates: 1" in p.stdout   # the null and the empty string are both blank


def test_cli_blank_text_cell_counts_as_one_message(tmp_path):
    f = write_csv(tmp_path / "m.csv", ["id", "text"], [[1, "a"], [2, ""], [3, "b"]])
    p = run_cli(str(f), cwd=tmp_path)
    assert p.returncode == 0, p.stderr
    assert "messages: 3" in p.stdout and "duplicates: 0" in p.stdout
    g = write_csv(tmp_path / "n.csv", ["id", "text"], [[1, ""], [2, ""]])
    p = run_cli(str(g), cwd=tmp_path)
    assert "messages: 2" in p.stdout and "duplicates: 1" in p.stdout


def test_cli_single_column_file_with_quoted_blank(tmp_path):
    f = tmp_path / "one.csv"
    f.write_text('text\na\n""\n""\n')
    p = run_cli(str(f), cwd=tmp_path)
    assert p.returncode == 0, p.stderr
    assert "messages: 3" in p.stdout and "duplicates: 1" in p.stdout


def test_cli_empty_lines_are_not_messages(tmp_path):
    f = tmp_path / "gaps.csv"
    f.write_text("id,text\n1,a\n\n2,a\n\n\n")          # a blank line in the middle and at the end
    p = run_cli(str(f), cwd=tmp_path)
    assert p.returncode == 0, p.stderr
    assert "messages: 2" in p.stdout and "duplicates: 1" in p.stdout


def test_cli_reads_windows_line_endings(tmp_path):
    f = tmp_path / "crlf.csv"
    f.write_bytes(b"id,text\r\n1,Hello\r\n2,hello!\r\n3,bye\r\n\r\n")
    p = run_cli(str(f), cwd=tmp_path)
    assert p.returncode == 0, p.stderr
    assert "messages: 3" in p.stdout and "duplicates: 1" in p.stdout


def test_cli_short_csv_row_is_a_blank_cell(tmp_path):
    f = tmp_path / "short.csv"
    f.write_text("id,text\n1,a\n2\n")                  # the second row has no text cell
    p = run_cli(str(f), cwd=tmp_path)
    assert p.returncode == 0, p.stderr
    assert "messages: 2" in p.stdout and "duplicates: 0" in p.stdout


def test_cli_header_only_file_reports_zero_messages(tmp_path):
    f = tmp_path / "empty.csv"
    f.write_text("text\n")
    p = run_cli(str(f), cwd=tmp_path)
    assert p.returncode == 0, p.stderr
    assert "messages: 0" in p.stdout and "duplicates: 0" in p.stdout
    assert "nan" not in p.stdout.lower()


def test_cli_handles_utf8_bom_and_quoted_newlines(tmp_path):
    f = tmp_path / "bom.csv"
    f.write_bytes('﻿text\n"line one\nline two"\n"Line   ONE line two"\n'.encode("utf-8"))
    p = run_cli(str(f), cwd=tmp_path)
    assert p.returncode == 0, p.stderr
    assert "messages: 2" in p.stdout and "duplicates: 1" in p.stdout


def test_cli_missing_file_exits_nonzero_and_names_it(tmp_path):
    p = run_cli(str(tmp_path / "nope.csv"), cwd=tmp_path)
    assert p.returncode == 1
    assert "nope.csv" in p.stderr and "not found" in p.stderr
    assert p.stdout == "" and "Traceback" not in p.stderr


def test_cli_missing_column_exits_nonzero_and_names_it(tmp_path):
    f = write_csv(tmp_path / "m.csv", ["id", "body"], [[1, "a"]])
    p = run_cli(str(f), "--column", "text", cwd=tmp_path)
    assert p.returncode == 1
    assert "'text'" in p.stderr and "m.csv" in p.stderr
    assert "id" in p.stderr and "body" in p.stderr     # lists the columns that do exist
    assert p.stdout == "" and "Traceback" not in p.stderr


def test_cli_jsonl_missing_column_names_the_line(tmp_path):
    f = tmp_path / "m.jsonl"
    f.write_text('{"text": "a"}\n{"other": "b"}\n')
    p = run_cli(str(f), cwd=tmp_path)
    assert p.returncode == 1
    assert "'text'" in p.stderr and "line 2" in p.stderr and "Traceback" not in p.stderr


def test_cli_jsonl_bad_json_and_non_string_value(tmp_path):
    f = tmp_path / "bad.jsonl"
    f.write_text('{"text": "a"}\n{not json}\n')
    p = run_cli(str(f), cwd=tmp_path)
    assert p.returncode == 1 and "line 2" in p.stderr and "Traceback" not in p.stderr
    g = tmp_path / "num.jsonl"
    g.write_text('{"text": "a"}\n{"text": 12}\n')
    p = run_cli(str(g), cwd=tmp_path)
    assert p.returncode == 1 and "line 2" in p.stderr and "Traceback" not in p.stderr


def test_cli_unknown_extension_and_empty_file_fail_clearly(tmp_path):
    f = tmp_path / "m.txt"
    f.write_text("a\n")
    p = run_cli(str(f), cwd=tmp_path)
    assert p.returncode == 1 and "m.txt" in p.stderr and ".csv" in p.stderr and "Traceback" not in p.stderr
    g = tmp_path / "zero.csv"
    g.write_text("")
    p = run_cli(str(g), cwd=tmp_path)
    assert p.returncode == 1 and "zero.csv" in p.stderr and "Traceback" not in p.stderr


def test_cli_directory_is_not_a_file(tmp_path):
    p = run_cli(str(tmp_path), cwd=tmp_path)
    assert p.returncode == 1 and "Traceback" not in p.stderr


def test_cli_without_a_file_prints_usage_and_exits_2(tmp_path):
    p = run_cli(cwd=tmp_path)
    assert p.returncode == 2 and "usage" in p.stderr.lower()


def test_cli_matches_the_function_on_a_real_sized_file(tmp_path):
    rng = random.Random(1)
    pool = [f"message number {i}" for i in range(6000)]
    texts = [rng.choice(pool) if rng.random() < 0.3 else f"unique {i}" for i in range(10003)]
    f = write_csv(tmp_path / "big.csv", ["text", "category"], [[t, "x"] for t in texts])
    expected = ds.duplicate_share(texts)
    started = time.perf_counter()
    code = ds.main([str(f), "--column", "text"])
    seconds = time.perf_counter() - started
    assert code == 0
    assert seconds < 5.0                              # plan: 10,003 messages in under 5 seconds
    assert ds.load_texts(f, "text") == texts
    assert expected.total == 10003 and expected.duplicates > 0


def test_main_returns_codes_instead_of_raising(tmp_path, capsys):
    assert ds.main([str(tmp_path / "missing.csv")]) == 1
    err = capsys.readouterr().err
    assert "missing.csv" in err
    assert ds.main([str(tmp_path / "missing.csv"), "--column", "x"]) == 1
