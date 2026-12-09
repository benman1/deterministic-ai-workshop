"""Task 1.4 of docs/hf_release_plan.md: the baselines table, with a source file and line for every row.

Three groups. (1) The building blocks of release/hf/baselines.py on small synthetic input. (2) The
checker against the real table, and against copies of it with one fault injected. (3) The command
line, run on temporary copies of the sources and of results.json, and the real results.json.
Everything fails at import until the script exists; group 3's last tests fail until it has run.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "release" / "hf"))
import baselines as bl  # noqa: E402

BGE = HERE / "release" / "hf" / "bge"
SOURCES = HERE / "release" / "hf" / "sources"
SCRIPT = HERE / "release" / "hf" / "baselines.py"


def real_rows():
    import train_router as tr
    return tr.load_rows()


def real_table():
    return bl.build_table(SOURCES, real_rows())


# ---- locate -----------------------------------------------------------------------------------

def test_locate_returns_the_one_line_that_holds_the_quote(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("first\nsecond line with 152 (76.0%)\nthird\n")
    assert bl.locate(f, "152 (76.0%)") == 2


def test_locate_refuses_a_quote_that_is_not_in_the_file(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("first\nsecond\n")
    with pytest.raises(ValueError, match="not found"):
        bl.locate(f, "missing")


def test_locate_refuses_a_quote_on_two_lines(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("score 5\nscore 5\n")
    with pytest.raises(ValueError, match="2 lines"):
        bl.locate(f, "score 5")


def test_locate_names_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.txt"):
        bl.locate(tmp_path / "nope.txt", "x")


# ---- most common route -----------------------------------------------------------------------

def rows_for(train_counts, test_counts):
    rows = []
    for split, counts in (("train", train_counts), ("test", test_counts)):
        for route, n in counts.items():
            rows += [{"label": route, "split": split, "id": f"{split}-{route}-{i}"} for i in range(n)]
    return rows


def test_most_common_route_scores_its_share_of_the_test_messages():
    rows = rows_for({"a": 5, "b": 3, "c": 1}, {"a": 2, "b": 6, "c": 2})
    got = bl.most_common_route(rows)
    assert (got["route"], got["k"], got["n"], got["tied"]) == ("a", 2, 10, ["a"])


def test_most_common_route_reports_a_tie_and_what_every_tied_route_scores():
    rows = rows_for({"a": 4, "b": 4, "c": 1}, {"a": 2, "b": 3, "c": 5})
    got = bl.most_common_route(rows)
    assert got["tied"] == ["a", "b"]
    assert got["k_by_tied_route"] == {"a": 2, "b": 3}
    assert got["route"] == "a" and got["k"] == 2  # the first tied route, in sorted order


def test_most_common_route_needs_training_and_test_rows():
    with pytest.raises(ValueError, match="training"):
        bl.most_common_route(rows_for({}, {"a": 2}))
    with pytest.raises(ValueError, match="test"):
        bl.most_common_route(rows_for({"a": 2}, {}))


# ---- the real table --------------------------------------------------------------------------

def test_real_table_passes_its_own_check():
    assert bl.check_table(real_table(), SOURCES) == []


def test_every_inventory_row_of_the_plan_has_at_least_one_measurement():
    table = real_table()
    assert {m["inventory"] for m in table} == set(bl.INVENTORY)
    assert len({m["id"] for m in table}) == len(table)


def test_majority_row_is_25_of_200_and_derived_from_the_data():
    row = next(m for m in real_table() if m["inventory"] == "most_common_route")
    assert (row["k"], row["n"]) == (25, 200)
    assert row["accuracy"] == 0.125
    assert row["source"]["derived_by"] == "most_common_route"
    assert len(row["tied"]) == 8, "all eight routes have 100 training messages, so the choice is a tie"


def test_headline_row_is_the_notebook_figure_194_of_200():
    row = next(m for m in real_table() if m["id"] == "bge_head_test")
    assert (row["k"], row["n"]) == (194, 200)
    assert row["wilson_95"] == [0.9361, 0.9862]
    assert row["cluster_95"] == [0.930, 0.995]


def test_the_not_yet_measured_qwen_head_is_not_a_baseline_row():
    """Kev is built on Qwen3.5 and has its own row. The frozen Qwen3.5 head is model A's own result (task 1.7)."""
    assert not [m for m in real_table() if m["model"].startswith("Qwen3.5")]


def test_every_row_has_a_source_that_exists_with_the_quote_on_the_cited_line():
    for m in real_table():
        src = m["source"]
        if "derived_by" in src:
            assert (SOURCES / Path(src["file"]).name).exists()
            continue
        path = SOURCES / Path(src["file"]).name
        assert path.is_file(), m["id"]
        lines = path.read_text().splitlines()
        assert src["quote"] in lines[src["line"] - 1], m["id"]


# ---- the checker, with one fault injected at a time ------------------------------------------

def _copy_sources(tmp_path):
    dst = tmp_path / "sources"
    shutil.copytree(SOURCES, dst)
    return dst


def _first(table, id_):
    return next(m for m in table if m["id"] == id_)


def test_check_flags_a_quote_that_is_not_on_the_cited_line():
    table = real_table()
    _first(table, "kev_0.8b_test")["source"]["line"] += 1
    problems = bl.check_table(table, SOURCES)
    assert any("kev_0.8b_test" in p and "line" in p for p in problems), problems


def test_check_flags_a_line_past_the_end_of_the_file():
    table = real_table()
    _first(table, "kev_0.8b_test")["source"]["line"] = 10_000
    problems = bl.check_table(table, SOURCES)
    assert any("kev_0.8b_test" in p and "10000" in p for p in problems), problems


def test_check_flags_a_source_file_that_does_not_exist():
    table = real_table()
    _first(table, "bge_head_test")["source"]["file"] = "release/hf/sources/nope.txt"
    problems = bl.check_table(table, SOURCES)
    assert any("bge_head_test" in p and "nope.txt" in p and "does not exist" in p for p in problems), problems


def test_check_flags_a_source_outside_the_sources_folder():
    table = real_table()
    _first(table, "bge_head_test")["source"]["file"] = "data/meridian_triage.jsonl"
    problems = bl.check_table(table, SOURCES)
    assert any("bge_head_test" in p and "release/hf/sources" in p for p in problems), problems


def test_check_flags_a_source_that_the_manifest_does_not_list(tmp_path):
    dst = _copy_sources(tmp_path)
    (dst / "stray.txt").write_text("a line with 5 in it\n")
    table = real_table()
    _first(table, "bge_head_test")["source"] = {"file": "release/hf/sources/stray.txt", "line": 1, "quote": "a line"}
    problems = bl.check_table(table, dst)
    assert any("stray.txt" in p and "manifest" in p for p in problems), problems


def test_check_flags_a_changed_source_file(tmp_path):
    dst = _copy_sources(tmp_path)
    f = dst / "gguf_levels_results.md"
    f.write_bytes(f.read_bytes() + b" ")
    problems = bl.check_table(real_table(), dst)
    assert any("gguf_levels_results.md" in p and "hash" in p for p in problems), problems


def test_check_flags_a_count_that_disagrees_with_the_printed_interval():
    table = real_table()
    row = _first(table, "modernbert_lr_test")
    row["k"] = 190
    row["accuracy"] = 190 / 200
    row["wilson_95"] = [round(x, 4) for x in bl.wilson(190, 200)]
    problems = bl.check_table(table, SOURCES)
    assert any("modernbert_lr_test" in p and "printed" in p for p in problems), problems


def test_check_flags_a_stored_interval_that_is_not_the_wilson_interval_of_the_count():
    table = real_table()
    _first(table, "bge_head_test")["wilson_95"] = [0.5, 0.6]
    problems = bl.check_table(table, SOURCES)
    assert any("bge_head_test" in p and "wilson" in p.lower() for p in problems), problems


def test_check_flags_more_right_than_asked():
    table = real_table()
    row = _first(table, "bge_head_test")
    row["k"], row["n"] = 201, 200
    problems = bl.check_table(table, SOURCES)
    assert any("bge_head_test" in p and "201" in p for p in problems), problems


def test_check_flags_a_duplicate_id():
    table = real_table()
    table.append(dict(table[0]))
    problems = bl.check_table(table, SOURCES)
    assert any("duplicate" in p and table[0]["id"] in p for p in problems), problems


def test_check_flags_a_missing_inventory_row():
    table = [m for m in real_table() if m["inventory"] != "kev"]
    problems = bl.check_table(table, SOURCES)
    assert any("kev" in p and "inventory" in p for p in problems), problems


def test_check_flags_an_empty_table():
    problems = bl.check_table([], SOURCES)
    assert problems and any("empty" in p for p in problems)


def test_check_flags_a_majority_row_that_the_data_no_longer_gives():
    table = real_table()
    row = _first(table, "most_common_route_test")
    row["k"] = 24
    row["accuracy"] = 24 / 200
    row["wilson_95"] = [round(x, 4) for x in bl.wilson(24, 200)]
    problems = bl.check_table(table, SOURCES, rows=real_rows())
    assert any("most_common_route_test" in p and "24" in p and "25" in p for p in problems), problems


# ---- the command line ------------------------------------------------------------------------

def _run(tmp_path, *extra, results=True, fresh=None):
    work = tmp_path / "work"
    if not work.exists():
        shutil.copytree(SOURCES, work / "sources")
        if results:
            shutil.copy(BGE / "results.json", work / "results.json")
        if fresh is not None:
            (work / "results.json").write_text(json.dumps(fresh))
    args = [sys.executable, "-I", str(SCRIPT), "--sources", str(work / "sources"),
            "--results", str(work / "results.json"), *extra]
    return subprocess.run(args, capture_output=True, text=True, cwd=tmp_path), work


def test_cli_writes_baselines_and_leaves_every_other_key_alone(tmp_path):
    before = json.loads((BGE / "results.json").read_text())
    before.pop("baselines", None)
    p, work = _run(tmp_path)
    assert p.returncode == 0, p.stderr
    after = json.loads((work / "results.json").read_text())
    assert after.pop("baselines") == json.loads(json.dumps(real_table()))
    assert after == before


def test_cli_rerun_gives_a_byte_identical_file(tmp_path):
    p, work = _run(tmp_path)
    assert p.returncode == 0, p.stderr
    first = (work / "results.json").read_bytes()
    p, _ = _run(tmp_path)
    assert p.returncode == 0, p.stderr
    assert (work / "results.json").read_bytes() == first


def test_cli_fills_a_results_file_that_has_no_other_keys_yet(tmp_path):
    """The Qwen results file of task 1.7 starts out like this."""
    p, work = _run(tmp_path, fresh={"model": {"repo": "Qwen/Qwen3.5-0.8B-Base"}})
    assert p.returncode == 0, p.stderr
    after = json.loads((work / "results.json").read_text())
    assert set(after) == {"model", "baselines"}
    assert len(after["baselines"]) == len(real_table())


def test_cli_prints_one_line_per_row_and_a_summary(tmp_path):
    p, _ = _run(tmp_path)
    assert p.returncode == 0, p.stderr
    out = p.stdout.splitlines()
    assert sum(l.startswith("row ") for l in out) == len(real_table())
    assert "most_common_route_test" in p.stdout and "25/200" in p.stdout
    assert out[-1].startswith("baselines:") and f"{len(real_table())} rows" in out[-1]


def test_cli_missing_results_exits_1_with_the_path_and_writes_nothing(tmp_path):
    p, work = _run(tmp_path, results=False)
    assert p.returncode == 1
    assert "results.json" in p.stderr and "not found" in p.stderr
    assert not (work / "results.json").exists()


def test_cli_results_that_are_not_json_exit_1_and_stay_as_they_were(tmp_path):
    p, work = _run(tmp_path)
    (work / "results.json").write_text("{not json")
    p, _ = _run(tmp_path)
    assert p.returncode == 1 and "not valid JSON" in p.stderr
    assert (work / "results.json").read_text() == "{not json"


def test_cli_results_that_are_a_list_exit_1(tmp_path):
    p, work = _run(tmp_path)
    (work / "results.json").write_text("[1, 2]")
    p, _ = _run(tmp_path)
    assert p.returncode == 1 and "JSON object" in p.stderr


def test_cli_refuses_a_changed_source_and_leaves_results_untouched(tmp_path):
    p, work = _run(tmp_path)
    keep = (work / "results.json").read_bytes()
    f = work / "sources" / "probe38_analysis.out"
    f.write_bytes(f.read_bytes() + b"x")
    p, _ = _run(tmp_path)
    assert p.returncode == 1
    assert "probe38_analysis.out" in p.stderr and "hash" in p.stderr
    assert (work / "results.json").read_bytes() == keep


def test_cli_refuses_a_bge_results_file_whose_count_differs_from_the_table(tmp_path):
    p, work = _run(tmp_path)
    res = json.loads((work / "results.json").read_text())
    res["test"]["k"] = 190
    (work / "results.json").write_text(json.dumps(res))
    keep = (work / "results.json").read_bytes()
    p, _ = _run(tmp_path)
    assert p.returncode == 1
    assert "194" in p.stderr and "190" in p.stderr
    assert (work / "results.json").read_bytes() == keep


# ---- the real results.json -------------------------------------------------------------------

def test_real_results_json_carries_the_table_and_it_checks_clean():
    res = json.loads((BGE / "results.json").read_text())
    assert "baselines" in res, "run release/hf/baselines.py"
    assert res["baselines"] == json.loads(json.dumps(real_table()))
    assert bl.check_table(res["baselines"], SOURCES, rows=real_rows()) == []
    for key in ("test", "cv", "head", "calibration_quality"):
        assert key in res, f"{key} was lost"


def test_real_results_json_rows_all_name_a_source_path_that_exists():
    res = json.loads((BGE / "results.json").read_text())
    assert len(res["baselines"]) >= 20
    for m in res["baselines"]:
        assert (HERE / m["source"]["file"]).is_file(), (m["id"], m["source"]["file"])
        for extra in m.get("also", []):
            assert (HERE / extra["file"]).is_file(), (m["id"], extra["file"])


def test_the_bge_row_in_the_table_is_the_count_in_the_models_own_results():
    res = json.loads((BGE / "results.json").read_text())
    row = _first(res["baselines"], "bge_head_test")
    assert (row["k"], row["n"]) == (res["test"]["k"], res["test"]["n"])
