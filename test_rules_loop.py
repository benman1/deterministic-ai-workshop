"""Tests for data/results/22_rules_loop/loop.py: scoring a rule list on the train and calibration splits.

These tests use made-up rows. They never read a Meridian test-split row. One check at the end reads
the committed round files and rules_final.py (calibration data only) once those exist.
"""
import ast
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parent
LOOP_DIR = ROOT / "data" / "results" / "22_rules_loop"
LOOP = LOOP_DIR / "loop.py"


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def loop():
    return load_module(LOOP, "rules_loop")


def row(i, label, text, split="train"):
    return {"id": f"r{i}", "label": label, "text": text, "split": split, "scenario": i}


def write_rows(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def write_rules(path, rules, extra=""):
    path.write_text(f"RULES = {rules!r}\n{extra}")


# ---------- firing ----------

def test_fires_is_case_insensitive_and_lists_every_group_that_matches(loop):
    rules = {"baggage_claim": [r"\bbag\b"], "refund_claim": [r"money back"]}
    assert loop.fires(rules, "My BAG is gone, I want MONEY BACK") == ["baggage_claim", "refund_claim"]
    assert loop.fires(rules, "hello") == []


def test_a_group_fires_when_any_one_of_its_patterns_matches(loop):
    rules = {"visa_entry_question": [r"visa", r"passport"]}
    assert loop.fires(rules, "passport check") == ["visa_entry_question"]


# ---------- per-route scoring ----------

def test_score_counts_firings_right_and_precision_per_route(loop):
    rules = {"baggage_claim": [r"bag"], "refund_claim": [r"refund"]}
    rows = [
        row(1, "baggage_claim", "bag lost"),
        row(2, "baggage_claim", "bag broken"),
        row(3, "refund_claim", "bag and refund"),  # both fire; baggage is wrong here
        row(4, "refund_claim", "refund please"),
        row(5, "out_of_scope", "hello"),  # nothing fires
    ]
    s = loop.score(rules, rows)
    assert s["n"] == 5
    assert s["per_route"]["baggage_claim"] == {"firings": 3, "right": 2, "precision": pytest.approx(2 / 3)}
    assert s["per_route"]["refund_claim"] == {"firings": 2, "right": 2, "precision": 1.0}
    assert s["any_fired"] == 4
    assert s["exactly_one_fired"] == 3
    assert s["exactly_one_right"] == 3
    assert s["no_group_fired"] == 1


def test_a_group_that_never_fires_has_null_precision(loop):
    s = loop.score({"baggage_claim": [r"zzz"]}, [row(1, "baggage_claim", "bag")])
    assert s["per_route"]["baggage_claim"] == {"firings": 0, "right": 0, "precision": None}


def test_scoring_no_rows_divides_by_nothing(loop):
    s = loop.score({"baggage_claim": [r"bag"]}, [])
    assert s["n"] == 0
    assert s["any_fired"] == 0
    assert s["coverage_any"] is None
    assert s["per_route"]["baggage_claim"]["precision"] is None


def test_misfires_and_non_firings_are_listed_for_the_author(loop):
    rules = {"baggage_claim": [r"bag"], "refund_claim": [r"refund"]}
    rows = [
        row(1, "baggage_claim", "bag lost"),
        row(2, "refund_claim", "bag and refund"),
        row(3, "out_of_scope", "hello"),
    ]
    mis = loop.misfires(rules, rows)
    assert mis == [{"id": "r2", "label": "refund_claim", "fired": ["baggage_claim", "refund_claim"],
                    "wrong": ["baggage_claim"], "text": "bag and refund"}]
    assert [r["id"] for r in loop.non_firings(rules, rows)] == ["r3"]


# ---------- keep rule ----------

@pytest.mark.parametrize("firings,right,kept", [
    (10, 9, True),    # exactly 0.90
    (20, 18, True),   # exactly 0.90
    (19, 17, False),  # 0.8947
    (9, 8, False),    # 0.889
    (5, 5, True),     # exactly 5 firings
    (4, 4, False),    # precision 1.0 but only 4 firings
    (0, 0, False),    # never fires
    (100, 90, True),
    (100, 89, False),
])
def test_keep_rule_needs_precision_of_nine_tenths_and_five_firings(loop, firings, right, kept):
    per_route = {"baggage_claim": {"firings": firings, "right": right, "precision": None}}
    assert (loop.keep_rule(per_route) == ["baggage_claim"]) is kept


def test_keep_rule_with_no_group_kept_is_an_empty_list(loop):
    assert loop.keep_rule({"baggage_claim": {"firings": 0, "right": 0, "precision": None}}) == []
    assert loop.keep_rule({}) == []


# ---------- answer rule ----------

def test_a_message_is_answered_only_when_exactly_one_kept_group_fires(loop):
    rules = {"baggage_claim": [r"bag"], "refund_claim": [r"refund"], "service_complaint": [r"rude"]}
    keep = ["baggage_claim", "refund_claim"]
    assert loop.answer(rules, keep, "my bag") == "baggage_claim"
    assert loop.answer(rules, keep, "bag and refund") is None  # two kept groups fire
    assert loop.answer(rules, keep, "hello") is None  # none fires
    assert loop.answer(rules, keep, "rude") is None  # a group fires, but it is not kept
    assert loop.answer(rules, keep, "bag, rude") == "baggage_claim"  # an unkept group does not count


def test_with_nothing_kept_no_message_is_answered(loop):
    assert loop.answer({"baggage_claim": [r"bag"]}, [], "my bag") is None


# ---------- rules file validation ----------

def test_rules_file_is_loaded_and_validated(loop, tmp_path):
    p = tmp_path / "r.py"
    write_rules(p, {"baggage_claim": [r"bag"]}, extra='KEEP = ["baggage_claim"]\n')
    assert loop.load_rules(p) == {"baggage_claim": [r"bag"]}


def test_unknown_route_names_the_route(loop, tmp_path):
    p = tmp_path / "r.py"
    write_rules(p, {"lost_property": [r"bag"]})
    with pytest.raises(ValueError, match="lost_property"):
        loop.load_rules(p)


def test_invalid_regex_names_route_and_pattern(loop, tmp_path):
    p = tmp_path / "r.py"
    write_rules(p, {"baggage_claim": [r"bag(("]})
    with pytest.raises(ValueError, match=r"baggage_claim.*bag\(\("):
        loop.load_rules(p)


def test_patterns_must_be_a_list_of_strings(loop, tmp_path):
    p = tmp_path / "r.py"
    write_rules(p, {"baggage_claim": "bag"})
    with pytest.raises(ValueError, match="baggage_claim"):
        loop.load_rules(p)


def test_missing_rules_file_is_a_clear_error(loop, tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.py"):
        loop.load_rules(tmp_path / "nope.py")


def test_rules_file_without_rules_is_a_clear_error(loop, tmp_path):
    p = tmp_path / "r.py"
    p.write_text("X = 1\n")
    with pytest.raises(ValueError, match="RULES"):
        loop.load_rules(p)


# ---------- the test split is never loaded ----------

def test_load_rows_drops_test_rows_from_the_file(loop, tmp_path):
    p = tmp_path / "data.jsonl"
    write_rows(p, [row(1, "baggage_claim", "a", "train"), row(2, "baggage_claim", "SECRET", "test"),
                   row(3, "baggage_claim", "c", "calibration")])
    got = loop.load_rows(("train", "calibration"), path=p)
    assert [r["id"] for r in got["train"]] == ["r1"]
    assert [r["id"] for r in got["calibration"]] == ["r3"]
    assert "test" not in got
    assert "SECRET" not in json.dumps(got)


def test_asking_for_the_test_split_is_refused(loop, tmp_path):
    p = tmp_path / "data.jsonl"
    write_rows(p, [row(1, "baggage_claim", "a", "test")])
    with pytest.raises(ValueError, match="test"):
        loop.load_rows(("train", "test"), path=p)


# ---------- the round file ----------

def make_round_inputs(tmp_path):
    data = tmp_path / "data.jsonl"
    rows = [row(i, "baggage_claim", "my bag is lost", "train") for i in range(6)]
    rows += [row(10 + i, "baggage_claim", "my bag is lost", "calibration") for i in range(5)]
    rows += [row(20, "refund_claim", "bag and money", "calibration"), row(21, "out_of_scope", "hi", "calibration")]
    rows += [row(30, "baggage_claim", "TESTSPLITTEXT bag", "test")]
    write_rows(data, rows)
    rules = tmp_path / "rules.py"
    write_rules(rules, {"baggage_claim": [r"\bbag\b"], "refund_claim": [r"money"]})
    return data, rules


def test_run_writes_round_json_from_train_and_calibration_only(loop, tmp_path):
    data, rules = make_round_inputs(tmp_path)
    out = loop.run(rules, 1, data_path=data, out_dir=tmp_path)
    assert out == tmp_path / "round_1.json"
    r = json.loads(out.read_text())
    assert r["round"] == 1
    assert r["rules_file"] == "rules.py"
    assert r["splits"]["train"]["n"] == 6
    assert r["splits"]["calibration"]["n"] == 7
    assert set(r["splits"]) == {"train", "calibration"}
    assert "TESTSPLITTEXT" not in out.read_text()
    cal = r["splits"]["calibration"]
    assert cal["per_route"]["baggage_claim"] == {"firings": 6, "right": 5, "precision": pytest.approx(5 / 6)}
    # 5 right of 6 firings is 0.833 (under 0.9), refund_claim fires once (under 5 firings): nothing is kept
    assert r["kept"] == []
    assert r["calibration_misfires"] == [{"id": "r20", "label": "refund_claim",
                                          "fired": ["baggage_claim", "refund_claim"], "wrong": ["baggage_claim"]}]
    assert r["calibration_non_firings"] == ["r21"]
    assert r["with_kept"]["calibration"] == {"answered": 0, "right": 0}


def test_run_is_deterministic(loop, tmp_path):
    data, rules = make_round_inputs(tmp_path)
    a = loop.run(rules, 1, data_path=data, out_dir=tmp_path).read_text()
    b = loop.run(rules, 1, data_path=data, out_dir=tmp_path).read_text()
    assert a == b


def test_run_reports_the_kept_list_and_what_it_answers(loop, tmp_path):
    data = tmp_path / "data.jsonl"
    rows = [row(i, "baggage_claim", "my bag", "calibration") for i in range(6)]
    rows += [row(10, "baggage_claim", "hello", "train")]
    write_rows(data, rows)
    rules = tmp_path / "rules.py"
    write_rules(rules, {"baggage_claim": [r"\bbag\b"]})
    r = json.loads(loop.run(rules, 3, data_path=data, out_dir=tmp_path).read_text())
    assert r["kept"] == ["baggage_claim"]
    assert r["with_kept"]["calibration"] == {"answered": 6, "right": 6}
    assert r["with_kept"]["train"] == {"answered": 0, "right": 0}


def test_run_with_empty_splits_does_not_crash(loop, tmp_path):
    data = tmp_path / "data.jsonl"
    write_rows(data, [row(1, "baggage_claim", "x", "test")])
    rules = tmp_path / "rules.py"
    write_rules(rules, {"baggage_claim": [r"bag"]})
    r = json.loads(loop.run(rules, 1, data_path=data, out_dir=tmp_path).read_text())
    assert r["splits"]["train"]["n"] == 0 and r["splits"]["calibration"]["n"] == 0
    assert r["kept"] == []


def test_command_line_reports_a_bad_rules_path_and_exits_nonzero(loop, capsys, tmp_path):
    code = loop.main([str(tmp_path / "missing.py"), "1"])
    assert code != 0
    assert "missing.py" in capsys.readouterr().err


def test_command_line_rejects_a_round_that_is_not_a_number(loop, capsys, tmp_path):
    code = loop.main([str(tmp_path / "x.py"), "one"])
    assert code != 0
    assert "round" in capsys.readouterr().err.lower()


# ---------- the directory stays light ----------

def test_no_file_in_the_rules_loop_directory_imports_torch_or_transformers():
    banned = {"torch", "transformers"}
    seen = []
    for path in LOOP_DIR.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                seen += [(path.name, a.name.split(".")[0]) for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                seen.append((path.name, node.module.split(".")[0]))
    assert [s for s in seen if s[1] in banned] == []


def test_loop_py_does_not_use_the_test_split_by_name():
    tree = ast.parse(LOOP.read_text())
    strings = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    # "test" appears only in the refusal; it is never in a splits tuple that is loaded
    assert not any(isinstance(n, ast.Tuple) and any(isinstance(e, ast.Constant) and e.value == "test" for e in n.elts)
                   for n in ast.walk(tree))
    assert "train" in strings and "calibration" in strings


# ---------- the committed artifacts agree with each other (calibration data only) ----------

def test_rules_final_differs_from_what_round_3_scored_only_in_the_keep_block():
    import hashlib
    import re
    final = LOOP_DIR / "rules_final.py"
    round3 = LOOP_DIR / "round_3.json"
    if not (final.exists() and round3.exists()):
        pytest.skip("rules_final.py and round_3.json are not written yet")
    placeholder = 'KEEP = []  # copied from round_3.json "kept" after round 3 (protocol.md step 4)\n'
    src = final.read_text()
    normalised, n = re.subn(r"^KEEP = \[.*?^\].*?\n", placeholder, src, flags=re.S | re.M)
    if n == 0:  # KEEP is still the one-line placeholder
        normalised = src
    assert n <= 1
    scored = json.loads(round3.read_text())["rules_file_sha256"]
    assert hashlib.sha256(normalised.encode()).hexdigest() == scored


def test_rules_final_keep_constant_equals_round_3_kept_list(loop):
    final = LOOP_DIR / "rules_final.py"
    round3 = LOOP_DIR / "round_3.json"
    if not (final.exists() and round3.exists()):
        pytest.skip("rules_final.py and round_3.json are not written yet")
    module = load_module(final, "rules_final_check")
    assert sorted(module.KEEP) == sorted(json.loads(round3.read_text())["kept"])
    assert set(module.KEEP) <= set(module.RULES)
