"""Tests for policy_llm_projection.py: the stop rule of task 2.2 in docs/policy_llm_plan.md.

The rule: if the projected time for 300 cases on both Qwen models exceeds 60 minutes, run 150 cases and record
why. The script recomputes the projection from the 40 probe rows (cases 0 to 19) in policy_llm_results.jsonl,
so the numbers in data/results/RESULTS_policy_llm.md cannot drift from the rows they came from.
"""
import json
from pathlib import Path

import pytest

import policy_llm_projection as pp

ROOT = Path(__file__).parent
CASE_DIR = ROOT / "data" / "results" / "26_policy_llm"
RESULTS_MD = ROOT / "data" / "results" / "RESULTS_policy_llm.md"
SMALL, LARGE = "qwen3-0.6b", "qwen3-1.7b"


def row(system, case_id, seconds, cut=False):
    return {"system": system, "model": "m", "case_id": case_id, "reply": "full", "parsed": "full", "plain": "full",
            "correct": True, "new_tokens": 32 if cut else 1, "hit_token_limit": cut, "seconds": seconds,
            "prompt_sha256": "0" * 16}


def probe(small_seconds, large_seconds, n=20, large_cut=()):
    """n probe rows per system; small_seconds / large_seconds are a number (same for every case) or a list."""
    def pick(value, i):
        return value[i] if isinstance(value, list) else value
    rows = []
    for i in range(n):
        rows.append(row(SMALL, i, pick(small_seconds, i)))
        rows.append(row(LARGE, i, pick(large_seconds, i), cut=i in large_cut))
    return rows


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def case_rows(n=300):
    """Cases that put days 1, 2, 13 and 14 (airline not cancelled) at ids 0, 1, 2, 3 and every other id on day 50."""
    out = []
    for i in range(n):
        days = {0: 1, 1: 2, 2: 13, 3: 14}.get(i, 50)
        out.append({"id": i, "days": days, "flex": i % 2 == 0, "airline": False, "plain": "full",
                    "source": "generator", "case_text": f"case {i}"})
    return out


# ---- reading the probe rows --------------------------------------------------------------------

def test_read_probe_keeps_only_the_first_twenty_cases_so_later_runs_do_not_move_the_projection(tmp_path):
    f = tmp_path / "r.jsonl"
    write_jsonl(f, probe(10.0, 20.0) + [row(SMALL, 20, 999.0), row(LARGE, 299, 999.0)])
    rows = pp.read_probe(f)
    assert len(rows) == 40
    assert max(r["case_id"] for r in rows) == 19


def test_read_probe_names_a_missing_file(tmp_path):
    with pytest.raises(pp.UserError, match="not found"):
        pp.read_probe(tmp_path / "nope.jsonl")


def test_read_probe_names_the_line_of_a_damaged_row(tmp_path):
    f = tmp_path / "r.jsonl"
    f.write_text(json.dumps(row(SMALL, 0, 1.0)) + "\n{not json\n", encoding="utf-8")
    with pytest.raises(pp.UserError, match="line 2"):
        pp.read_probe(f)


@pytest.mark.parametrize("bad", [0, -3.0, True, "12", None, float("nan"), float("inf")])
def test_read_probe_refuses_a_seconds_value_that_is_not_a_positive_finite_number(tmp_path, bad):
    f = tmp_path / "r.jsonl"
    rows = probe(10.0, 20.0)
    rows[0]["seconds"] = bad
    write_jsonl(f, rows)
    with pytest.raises(pp.UserError, match="seconds"):
        pp.read_probe(f)


def test_read_probe_refuses_a_system_with_fewer_than_twenty_probe_rows(tmp_path):
    f = tmp_path / "r.jsonl"
    write_jsonl(f, [r for r in probe(10.0, 20.0) if not (r["system"] == LARGE and r["case_id"] == 7)])
    with pytest.raises(pp.UserError, match="19 of 20 probe rows.*for qwen3-1.7b"):
        pp.read_probe(f)


def test_read_probe_refuses_an_unknown_system(tmp_path):
    f = tmp_path / "r.jsonl"
    write_jsonl(f, probe(10.0, 20.0) + [row("qwen3-8b", 0, 5.0)])
    with pytest.raises(pp.UserError, match="qwen3-8b"):
        pp.read_probe(f)


# ---- the numbers -------------------------------------------------------------------------------

def test_stats_of_one_system():
    rows = probe([10.0] * 19 + [110.0], [20.0] * 17 + [100.0, 100.0, 100.0], large_cut=(17, 18, 19))
    small, large = pp.stats(rows, SMALL), pp.stats(rows, LARGE)
    assert (small.n, small.median, small.mean, small.fastest, small.cut) == (20, 10.0, 15.0, 10.0, 0)
    assert (large.n, large.median, large.mean, large.fastest, large.cut) == (20, 20.0, 32.0, 20.0, 3)


def test_projection_multiplies_seconds_per_case_by_cases_and_adds_the_two_models():
    s = {SMALL: pp.stats(probe(10.0, 20.0), SMALL), LARGE: pp.stats(probe(10.0, 20.0), LARGE)}
    # (10 s + 20 s) per case x 300 cases = 9,000 s = 150 minutes
    assert pp.minutes(s, "median", 300) == pytest.approx(150.0)
    assert pp.minutes(s, "median", 150) == pytest.approx(75.0)


def test_the_three_bases_differ_when_one_case_is_slow():
    rows = probe([10.0] * 19 + [210.0], 20.0)
    s = {name: pp.stats(rows, name) for name in (SMALL, LARGE)}
    assert pp.minutes(s, "fastest", 300) == pytest.approx(150.0)
    assert pp.minutes(s, "median", 300) == pytest.approx(150.0)
    assert pp.minutes(s, "mean", 300) == pytest.approx(150.0 + 300 * 10.0 / 60)       # mean of the small model is 20 s


def test_projection_refuses_an_unknown_basis():
    s = {SMALL: pp.stats(probe(1.0, 1.0), SMALL), LARGE: pp.stats(probe(1.0, 1.0), LARGE)}
    with pytest.raises(ValueError, match="basis"):
        pp.minutes(s, "max", 300)


# ---- the decision ------------------------------------------------------------------------------

def test_the_rule_reduces_to_150_when_the_projection_is_over_sixty_minutes():
    assert pp.decide(probe(10.0, 20.0)).cases == 150


def test_the_rule_keeps_300_at_exactly_sixty_minutes_because_the_plan_says_exceeds():
    # (6 s + 6 s) per case x 300 cases = 3,600 s = 60 minutes exactly
    d = pp.decide(probe(6.0, 6.0))
    assert d.minutes_300 == pytest.approx(60.0)
    assert d.cases == 300


def test_the_rule_reduces_just_over_the_limit():
    assert pp.decide(probe(6.0, 6.01)).cases == 150


def test_the_rule_says_when_the_bases_do_not_agree():
    # median 5 + 5 s: 50 minutes; mean (one 400 s case among 20): 25 s + 5 s, far over 60 minutes
    d = pp.decide(probe([5.0] * 19 + [400.0], 5.0))
    assert d.cases == 300                    # decided on the median, the basis the plan's note names
    assert d.agree is False


def test_the_rule_says_when_the_bases_agree():
    assert pp.decide(probe(10.0, 20.0)).agree is True


# ---- the case set ------------------------------------------------------------------------------

def test_threshold_counts_use_only_cases_the_airline_did_not_cancel():
    cases = case_rows(10)
    cases[0]["airline"] = True                           # a threshold day, but the airline cancelled: not counted
    counts = pp.threshold_counts(cases)
    assert counts[(1, True)] == 0
    assert counts[(2, False)] == 1 and counts[(13, True)] == 1 and counts[(14, False)] == 1
    assert sum(counts.values()) == 3


def test_threshold_counts_list_all_eight_values_even_when_empty():
    assert len(pp.threshold_counts([])) == 8


# ---- the block and the file --------------------------------------------------------------------

def test_the_block_states_the_decision_the_projection_and_the_limit():
    block = pp.render_block(probe(10.0, 20.0), case_rows())
    assert pp.BEGIN in block and pp.END in block
    assert "Decision 2.2: REDUCE TO 150 CASES" in block
    assert "150.0 minutes" in block and "limit 60" in block
    assert "ids 0 to 149" in block


def test_the_block_never_prints_the_limit_for_a_projection_that_is_not_the_limit():
    over = pp.render_block(probe(6.0, 6.01), case_rows())          # 60.05 minutes: reduces
    assert "Decision 2.2: REDUCE TO 150 CASES" in over and "60.05 minutes" in over
    under = pp.render_block(probe(6.0, 5.99), case_rows())         # 59.95 minutes: keeps
    assert "Decision 2.2: KEEP 300 CASES" in under and "59.95 minutes" in under
    exact = pp.render_block(probe(6.0, 6.0), case_rows())
    assert "KEEP 300 CASES" in exact and "60.0 minutes" in exact and "60.00" not in exact


def test_the_block_for_a_fast_machine_keeps_300():
    block = pp.render_block(probe(2.0, 2.0), case_rows())
    assert "Decision 2.2: KEEP 300 CASES" in block


def test_main_writes_the_file_and_check_accepts_it(tmp_path):
    results, md, cases = tmp_path / "r.jsonl", tmp_path / "RESULTS.md", tmp_path / "cases.jsonl"
    write_jsonl(results, probe(10.0, 20.0))
    write_jsonl(cases, case_rows())
    args = ["--results", str(results), "--cases", str(cases), "--out", str(md)]
    assert pp.main(args) == 0
    text = md.read_text(encoding="utf-8")
    assert "REDUCE TO 150 CASES" in text and text.count(pp.BEGIN) == 1
    assert pp.main(args + ["--check"]) == 0


def test_main_keeps_the_text_outside_the_markers_when_it_rewrites(tmp_path):
    results, md, cases = tmp_path / "r.jsonl", tmp_path / "RESULTS.md", tmp_path / "cases.jsonl"
    write_jsonl(results, probe(10.0, 20.0))
    write_jsonl(cases, case_rows())
    args = ["--results", str(results), "--cases", str(cases), "--out", str(md)]
    pp.main(args)
    md.write_text("HAND WRITTEN TOP\n" + md.read_text(encoding="utf-8") + "HAND WRITTEN BOTTOM\n", encoding="utf-8")
    write_jsonl(results, probe(11.0, 21.0))
    assert pp.main(args) == 0
    text = md.read_text(encoding="utf-8")
    assert text.startswith("HAND WRITTEN TOP\n") and text.endswith("HAND WRITTEN BOTTOM\n")
    assert "11.0" in text


def test_check_fails_with_the_changed_line_when_a_number_was_edited_by_hand(tmp_path, capsys):
    results, md, cases = tmp_path / "r.jsonl", tmp_path / "RESULTS.md", tmp_path / "cases.jsonl"
    write_jsonl(results, probe(10.0, 20.0))
    write_jsonl(cases, case_rows())
    args = ["--results", str(results), "--cases", str(cases), "--out", str(md)]
    pp.main(args)
    md.write_text(md.read_text(encoding="utf-8").replace("150.0 minutes", "35.0 minutes"), encoding="utf-8")
    assert pp.main(args + ["--check"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error:") and "edited or is out of date" in err


def test_main_will_not_overwrite_a_file_without_the_markers(tmp_path, capsys):
    results, md, cases = tmp_path / "r.jsonl", tmp_path / "RESULTS.md", tmp_path / "cases.jsonl"
    write_jsonl(results, probe(10.0, 20.0))
    write_jsonl(cases, case_rows())
    md.write_text("my notes\n", encoding="utf-8")
    assert pp.main(["--results", str(results), "--cases", str(cases), "--out", str(md)]) == 1
    assert md.read_text(encoding="utf-8") == "my notes\n"
    assert "markers" in capsys.readouterr().err


def test_check_without_a_file_is_an_error_not_a_pass(tmp_path, capsys):
    results, cases = tmp_path / "r.jsonl", tmp_path / "cases.jsonl"
    write_jsonl(results, probe(10.0, 20.0))
    write_jsonl(cases, case_rows())
    assert pp.main(["--results", str(results), "--cases", str(cases), "--out", str(tmp_path / "none.md"), "--check"]) == 1
    assert "not found" in capsys.readouterr().err


def test_a_damaged_results_file_is_a_one_line_error_and_writes_nothing(tmp_path, capsys):
    results, md, cases = tmp_path / "r.jsonl", tmp_path / "RESULTS.md", tmp_path / "cases.jsonl"
    results.write_text("garbage\n", encoding="utf-8")
    write_jsonl(cases, case_rows())
    assert pp.main(["--results", str(results), "--cases", str(cases), "--out", str(md)]) == 1
    assert not md.exists()
    err = capsys.readouterr().err
    assert err.startswith("error:") and "Traceback" not in err


# ---- the committed files -----------------------------------------------------------------------

def test_the_committed_results_file_holds_the_block_the_script_would_write():
    text = RESULTS_MD.read_text(encoding="utf-8")
    probe_rows = pp.read_probe(CASE_DIR / "policy_llm_results.jsonl")
    cases = [json.loads(line) for line in (CASE_DIR / "cases.jsonl").read_text(encoding="utf-8").splitlines()]
    block = pp.render_block(probe_rows, cases)
    assert block in text, "the generated block in RESULTS_policy_llm.md is stale: run policy_llm_projection.py"


def test_the_committed_decision_is_to_reduce_to_150_cases():
    d = pp.decide(pp.read_probe(CASE_DIR / "policy_llm_results.jsonl"))
    assert d.cases == 150 and d.agree is True
    assert d.minutes_300 > 60.0
