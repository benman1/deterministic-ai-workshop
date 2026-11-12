"""Tests for policy_reason_summary.py (task 3.1 of docs/policy_followup_plan.md).

The fixture is a small policy world in a temporary folder: 12 five-rule cases that hold 10 distinct sentences (7 cases and
5 sentences need `partial` or `deny`), the one-word rows of both Qwen models, their reason-first rows and their first-token
rows. The counts are small enough to check by hand; each test says where its numbers come from. No model is loaded.
"""
import json
import math
from pathlib import Path

import pytest
from scipy.stats import binomtest

import policy_llm_firsttoken as ftk
import policy_llm_reason as reason
import policy_llm_run as run
import policy_reason_summary as sm
from ncm_faithfulness_summary import wilson_interval
from ncm_generate import UserError
from test_policy_llm_summary import another_process_is_writing

ONE_WORD = "Answer with one word: full, partial or deny."
TEMPLATE = ("Rules.\nOutcomes: full is a full refund, partial is half the fare, deny is no refund.\n\n{case}\n\n"
            + ONE_WORD + "\n")
SMALL, LARGE = "qwen3-0.6b", "qwen3-1.7b"

# (days, flex, airline, plain, deciding rule). The sentence of a case is made from its facts, so ids 1 and 10 share one
# sentence and so do ids 2 and 8: 12 cases, 10 sentences. Non-full cases: ids 1, 2, 3, 5, 7, 8, 10 (5 sentences).
FIVE = [(50, False, False, "full", "R3"), (1, False, False, "deny", "R5"), (2, False, False, "partial", "R4"),
        (13, False, False, "partial", "R4"), (14, False, False, "full", "R3"), (0, False, False, "deny", "R5"),
        (1, False, True, "full", "R1"), (5, False, False, "partial", "R4"), (2, False, False, "partial", "R4"),
        (20, False, False, "full", "R3"), (1, False, False, "deny", "R5"), (40, False, False, "full", "R3")]
N = len(FIVE)
NON_FULL = [1, 2, 3, 5, 7, 8, 10]


def sentence(days, flex, airline):
    return (f"The {'airline' if airline else 'customer'} cancelled a {'flexible' if flex else 'standard'} fare booking "
            f"{days} days before departure.")


def jsonl(path: Path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def read(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def edit_rows(path: Path, fn):
    rows = read(path)
    fn(rows)
    jsonl(path, rows)


def one_word_row(system, cid, cases, reply, **extra):
    plain = cases[cid]["plain"]
    parsed = run.parse_outcome(reply)
    row = {"system": system, "model": system, "case_id": cid, "reply": reply, "parsed": parsed, "plain": plain,
           "correct": parsed == plain, "new_tokens": 1, "hit_token_limit": False, "seconds": 2.0 + cid,
           "prompt_sha256": run.prompt_hash(run.fill_prompt(TEMPLATE, cases[cid]["case_text"]))}
    row.update(extra)
    return row


def reason_row(system, cid, cases, reply, cut=False):
    plain = cases[cid]["plain"]
    parsed = reason.parse_answer_line(reply)
    return {"system": system, "model": system, "case_id": cid, "reply": reply, "parsed": parsed, "plain": plain,
            "correct": parsed == plain, "new_tokens": 256 if cut else 40, "hit_token_limit": cut, "seconds": 20.0 + cid,
            "prompt_sha256": run.prompt_hash(run.fill_prompt(reason.reason_template(TEMPLATE), cases[cid]["case_text"])),
            "first_word": run.parse_outcome(reply)}


def answer(cases, cid, word=None, rule="R4"):
    return f"**Rule that applies:** {rule}\nAnswer: {word or cases[cid]['plain']}"


def large_reply(cases, cid):
    if cid == 3:
        return answer(cases, cid, "deny")                       # partial answered deny
    if cid == 5:
        return "R5 applies, because the customer cancelled and so"       # cut: no Answer line
    return answer(cases, cid)


SMALL_WORDS = {9: "partial", 1: "full", 10: "full", 5: "partial", 7: "full"}     # the rest are right


def small_reply(cases, cid):
    return answer(cases, cid, SMALL_WORDS.get(cid))


ORDER_TEMPLATES = ftk.order_templates(TEMPLATE)


def first_row(system, order, cid, cases, p, top_token, top_outcome, top_prob=None):
    pf, pp, pd = p
    return {"system": system, "model": system, "case_id": cid, "order": order, "plain": cases[cid]["plain"],
            "p_full": pf, "p_partial": pp, "p_deny": pd, "top_token": top_token, "top_token_id": 100 + len(top_token),
            "top_prob": top_prob if top_prob is not None else max(pf, pp, pd), "top_outcome": top_outcome, "seconds": 1.5,
            "prompt_sha256": run.prompt_hash(run.fill_prompt(ORDER_TEMPLATES[order], cases[cid]["case_text"]))}


def first_rows(cases):
    """1.7B original: ids 1 and 10 (one sentence) lean to deny, the rest of the non-full cases to full; 1.7B reversed:
    full everywhere. 0.6B original: full everywhere; 0.6B reversed: id 5 starts with the token `den`, which is no outcome word."""
    rows = []
    for cid in range(N):
        nonfull = cases[cid]["plain"] != "full"
        if cid in (1, 10):
            rows.append(first_row(LARGE, "original", cid, cases, (0.02, 0.03, 0.95), "deny", "deny"))
        else:
            rows.append(first_row(LARGE, "original", cid, cases, (0.9, 0.06, 0.03) if nonfull else (0.99, 0.005, 0.005), "full", "full"))
        rows.append(first_row(LARGE, "reversed", cid, cases, (0.999, 0.0005, 0.0005), "full", "full"))
        rows.append(first_row(SMALL, "original", cid, cases, (0.8, 0.1, 0.05), "full", "full"))
        if cid == 5:
            rows.append(first_row(SMALL, "reversed", cid, cases, (0.2, 0.1, 0.1), "den", None, top_prob=0.5))
        else:
            rows.append(first_row(SMALL, "reversed", cid, cases, (0.6, 0.2, 0.1) if nonfull else (0.7, 0.2, 0.05), "full", "full"))
    return rows


def build(folder: Path):
    cases = [{"id": i, "days": d, "flex": f, "airline": a, "plain": o, "source": "generator", "case_text": sentence(d, f, a)}
             for i, (d, f, a, o, _) in enumerate(FIVE)]
    jsonl(folder / "cases.jsonl", cases)
    (folder / "prompt.txt").write_text(TEMPLATE, encoding="utf-8")
    (folder / "reason_prompt.txt").write_text(reason.reason_template(TEMPLATE), encoding="utf-8")
    meta = {"cases_sha256": run.sha256_hex((folder / "cases.jsonl").read_bytes()),
            "prompt_sha256": run.sha256_hex((folder / "prompt.txt").read_bytes())}
    (folder / "cases.meta.json").write_text(json.dumps(meta), encoding="utf-8")
    one = [one_word_row(SMALL, i, cases, "full") for i in range(N)]
    one += [one_word_row(LARGE, i, cases, "deny" if i in (1, 10) else "full") for i in range(N)]
    one.append({"provider": "openrouter", "system": "v/a:free", "case_id": 999, "reply": 5})     # hosted: skipped unread
    jsonl(folder / "policy_llm_results.jsonl", one)
    rows = [reason_row(SMALL, i, cases, small_reply(cases, i)) for i in range(N)]
    rows += [reason_row(LARGE, i, cases, large_reply(cases, i), cut=i == 5) for i in range(N)]
    jsonl(folder / "policy_reason_results.jsonl", rows)
    jsonl(folder / "policy_firsttoken_results.jsonl", first_rows(cases))
    return cases


@pytest.fixture
def folder(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    build(d)
    return d


@pytest.fixture
def data(folder):
    return sm.load(folder, cases_run=N)


@pytest.fixture
def blocks(data):
    return sm.render_all(data)


def load_error(folder, match):
    with pytest.raises(UserError, match=match):
        sm.load(folder, cases_run=N)


# ---- the exact one-sided McNemar test ---------------------------------------------------------------

@pytest.mark.parametrize("better,worse", [(22, 0), (23, 0), (7, 0), (4, 0), (5, 1), (3, 3), (0, 4), (10, 2), (0, 0), (1, 0)])
def test_mcnemar_one_sided_matches_scipy_binomial(better, worse):
    n = better + worse
    want = 1.0 if n == 0 else binomtest(better, n, 0.5, alternative="greater").pvalue
    assert sm.mcnemar_one_sided(better, worse) == pytest.approx(want, rel=1e-9)


def test_mcnemar_one_sided_known_values():
    assert sm.mcnemar_one_sided(3, 0) == 1 / 8
    assert sm.mcnemar_one_sided(4, 0) == 1 / 16            # the smallest p four discordant pairs can give: above 0.05
    assert sm.mcnemar_one_sided(5, 0) == 1 / 32            # five can give 0.031: below 0.05
    assert sm.mcnemar_one_sided(2, 2) == 11 / 16


def test_mcnemar_one_sided_is_one_when_there_are_no_discordant_pairs_and_refuses_negative_counts():
    assert sm.mcnemar_one_sided(0, 0) == 1.0
    with pytest.raises(ValueError, match="negative"):
        sm.mcnemar_one_sided(-1, 2)


# ---- decisions ------------------------------------------------------------------------------------

def test_a_pair_test_needs_alpha_and_more_pairs_won_by_the_new_prompt():
    assert sm.decide_pair(sm.PairCounts(2, 22, 0, 12))              # P4's real counts: p = 2.4e-7
    assert sm.decide_pair(sm.PairCounts(0, 5, 0, 0))                # 1/32 = 0.031
    assert not sm.decide_pair(sm.PairCounts(0, 4, 0, 0))            # 1/16 = 0.0625: four pairs can never reach 0.05
    assert not sm.decide_pair(sm.PairCounts(0, 0, 9, 0))            # the one-word prompt won: never supported
    assert not sm.decide_pair(sm.PairCounts(5, 0, 0, 5))            # nothing discordant


def test_p6_holds_only_when_the_lower_end_is_above_the_limit():
    assert sm.decide_p6(136, 150, 0.76)                             # 136 of 150: lower end 84.9%
    assert not sm.decide_p6(114, 150, 0.76)                         # the always-full rule itself
    lower = wilson_interval(77, 81)[0]
    assert sm.decide_p6(77, 81, 71 / 81) and lower > 71 / 81
    assert not sm.decide_p6(77, 81, 0.99)


def test_the_limit_of_p6_is_the_rate_of_the_always_full_rule():
    assert sm.P6_LIMIT == 0.76 and 114 / 150 == 0.76


# ---- the rules ------------------------------------------------------------------------------------

@pytest.mark.parametrize("days,flex,airline,rule", [
    (0, False, True, "R1"), (100, True, True, "R1"), (2, True, False, "R2"), (365, True, False, "R2"),
    (1, True, False, "R5"), (0, True, False, "R5"), (14, False, False, "R3"), (13, False, False, "R4"),
    (2, False, False, "R4"), (1, False, False, "R5"), (0, False, False, "R5")])
def test_deciding_rule_follows_the_five_rules_in_priority_order(days, flex, airline, rule):
    assert sm.deciding_rule({"days": days, "flex": flex, "airline": airline}) == rule


def test_each_fixture_case_has_the_deciding_rule_and_outcome_written_down_by_hand():
    for (d, f, a, plain, rule) in FIVE:
        assert sm.deciding_rule({"days": d, "flex": f, "airline": a}) == rule and sm.RULE_OUTCOME[rule] == plain


def test_rules_named_lists_each_rule_once_in_order_of_first_mention():
    assert sm.rules_named("Rule R3 does not fit, so R4. R3 again; also R10 and xR2 and R5.") == ["R3", "R4", "R5"]
    assert sm.rules_named("no rule named") == []


# ---- sentences ------------------------------------------------------------------------------------

def test_sentence_groups_collect_the_case_ids_of_each_sentence(data):
    groups = sm.sentence_groups(data.cases)
    assert len(groups) == 10 and sorted(len(v) for v in groups.values()) == [1] * 8 + [2, 2]
    assert groups[sentence(1, False, False)] == [1, 10] and groups[sentence(2, False, False)] == [2, 8]


def test_sentence_verdicts_say_which_sentences_a_model_got_right(data):
    verdicts = sm.sentence_verdicts(data.reason[LARGE], data.cases, "test")
    assert sum(verdicts.values()) == 8 and not verdicts[sentence(13, False, False)] and not verdicts[sentence(0, False, False)]


def test_a_sentence_with_two_different_replies_stops_the_reading(data):
    rows = {i: dict(r) for i, r in data.reason[LARGE].items()}
    rows[10] = dict(rows[10], parsed="full", correct=False)             # ids 1 and 10 share a sentence and answered differently
    with pytest.raises(UserError, match=r"same sentence.*\[1, 10\]|\[1, 10\].*same sentence"):
        sm.sentence_verdicts(rows, data.cases, "qwen3-1.7b reason-first")


def test_pair_counts_split_the_cases_into_the_four_cells():
    new = {1: True, 2: True, 3: False, 4: False, 5: True}
    old = {1: True, 2: False, 3: True, 4: False, 5: False}
    c = sm.pair_counts(new, old)
    assert c == sm.PairCounts(both=1, only_new=2, only_old=1, neither=1) and c.discordant == 3
    with pytest.raises(ValueError, match="same keys"):
        sm.pair_counts({1: True}, {2: True})


def test_the_reading_goes_to_the_first_k_distinct_non_full_sentences_by_lowest_case_id(data):
    assert sm.pick_for_reading(data.cases, 3) == [1, 2, 3]
    assert sm.pick_for_reading(data.cases, 5) == [1, 2, 3, 5, 7]
    assert sm.pick_for_reading(data.cases, 9) == [1, 2, 3, 5, 7]          # only five non-full sentences exist
    with pytest.raises(ValueError, match="at least one"):
        sm.pick_for_reading(data.cases, 0)


def test_the_sentence_that_says_which_reading_a_conclusion_rests_on():
    both = sm.reading_sentence("P4", True, True, 36, 10)
    assert "36 pairs" in both and "10 distinct sentences" in both and "both readings" in both
    only_cases = sm.reading_sentence("P5", True, False, 36, 10)
    assert "36 pairs" in only_cases and "rests on the 36-pair reading alone" in only_cases
    neither = sm.reading_sentence("P4", False, False, 36, 10)
    assert "on neither reading" in neither
    only_sent = sm.reading_sentence("P6", False, True, 150, 81)
    assert "81 distinct sentences alone" in only_sent


# ---- loading and refusing ---------------------------------------------------------------------------

def test_load_reads_every_row_of_the_fixture(data):
    assert len(data.cases) == N and set(data.one) == {SMALL, LARGE} == set(data.reason)
    assert all(len(rows) == N for rows in data.one.values()) and all(len(rows) == N for rows in data.reason.values())
    assert {k: len(v) for k, v in data.first.items()} == {(s, o): N for s in (SMALL, LARGE) for o in ("original", "reversed")}


def test_hosted_rows_in_the_one_word_file_are_left_alone(data):
    assert "v/a:free" not in data.one


def test_a_missing_reason_row_names_the_model_and_the_case(folder):
    edit_rows(folder / "policy_reason_results.jsonl", lambda rows: rows.remove(next(r for r in rows if r["system"] == LARGE and r["case_id"] == 4)))
    load_error(folder, r"qwen3-1\.7b.*reason-first.*missing \[4\]|reason-first.*qwen3-1\.7b.*missing \[4\]")


def test_a_repeated_reason_row_is_named_with_its_line(folder):
    edit_rows(folder / "policy_reason_results.jsonl", lambda rows: rows.append(dict(rows[3])))
    load_error(folder, r"policy_reason_results\.jsonl line 25.*qwen3-0\.6b case 3 appears twice")


def test_a_reason_row_for_a_case_beyond_the_analysed_ones_is_refused(folder):
    edit_rows(folder / "policy_reason_results.jsonl", lambda rows: rows[0].update(case_id=12))
    load_error(folder, r"line 1.*case_id 12 is not one of the 12 cases")


def test_a_reason_row_of_another_system_is_refused(folder):
    edit_rows(folder / "policy_reason_results.jsonl", lambda rows: rows[0].update(system="qwen3-4b"))
    load_error(folder, r"line 1.*unknown system 'qwen3-4b'")


def test_a_wrong_plain_outcome_is_refused_with_the_line_and_case(folder):
    edit_rows(folder / "policy_reason_results.jsonl", lambda rows: rows[2].update(plain="deny"))
    load_error(folder, r"line 3.*plain outcome 'deny' differs from the cases file \('partial'\) for case 2")


def test_a_parsed_word_that_is_not_the_answer_line_is_refused(folder):
    edit_rows(folder / "policy_reason_results.jsonl", lambda rows: rows[0].update(parsed="deny", correct=False))
    load_error(folder, r"line 1.*parsed 'deny' is not what the Answer-line rule reads from the reply \('full'\)")


def test_a_first_word_that_is_not_the_first_word_reading_is_refused(folder):
    edit_rows(folder / "policy_reason_results.jsonl", lambda rows: rows[0].update(first_word="deny"))
    load_error(folder, r"line 1.*first_word 'deny'")


def test_a_correct_flag_that_disagrees_is_refused(folder):
    edit_rows(folder / "policy_reason_results.jsonl", lambda rows: rows[0].update(correct=False))
    load_error(folder, r"line 1.*correct is False but parsed 'full' against plain 'full'")


def test_a_reason_row_made_with_the_one_word_prompt_is_refused(folder):
    cases = read(folder / "cases.jsonl")
    one_hash = run.prompt_hash(run.fill_prompt(TEMPLATE, cases[0]["case_text"]))
    edit_rows(folder / "policy_reason_results.jsonl", lambda rows: rows[0].update(prompt_sha256=one_hash))
    load_error(folder, r"line 1.*prompt hash differs.*another prompt")


@pytest.mark.parametrize("field,value,message", [("seconds", 0, "seconds"), ("hit_token_limit", "no", "hit_token_limit"),
                                                 ("new_tokens", -1, "new_tokens"), ("reply", 5, "reply is not text")])
def test_a_reason_row_with_a_bad_field_is_refused(folder, field, value, message):
    edit_rows(folder / "policy_reason_results.jsonl", lambda rows: rows[0].update({field: value}))
    load_error(folder, message)


def test_a_changed_prompt_stops_before_any_row_is_read(folder):
    (folder / "prompt.txt").write_text(TEMPLATE.replace("Rules.", "Other rules."), encoding="utf-8")
    load_error(folder, "SHA-256 mismatch")


def test_a_reworded_reason_prompt_is_refused(folder):
    p = folder / "reason_prompt.txt"
    p.write_text(p.read_text().replace("First name", "First say"), encoding="utf-8")
    load_error(folder, "is not prompt.txt with its last line replaced")


def test_a_missing_file_is_named(folder):
    (folder / "policy_firsttoken_results.jsonl").unlink()
    load_error(folder, "first-token results file not found")


def test_one_word_rows_missing_for_a_case_are_named(folder):
    edit_rows(folder / "policy_llm_results.jsonl", lambda rows: rows.remove(next(r for r in rows if r.get("system") == SMALL and r.get("case_id") == 7)))
    load_error(folder, r"qwen3-0\.6b.*one-word.*missing \[7\]|one-word.*qwen3-0\.6b.*missing \[7\]")


def test_a_missing_first_token_row_names_model_order_and_case(folder):
    edit_rows(folder / "policy_firsttoken_results.jsonl",
              lambda rows: rows.remove(next(r for r in rows if (r["system"], r["order"], r["case_id"]) == (SMALL, "reversed", 9))))
    load_error(folder, r"qwen3-0\.6b.*reversed.*missing \[9\]")


def test_a_repeated_first_token_row_is_refused(folder):
    edit_rows(folder / "policy_firsttoken_results.jsonl", lambda rows: rows.append(dict(rows[0])))
    load_error(folder, r"line 49.*qwen3-1\.7b original case 0 appears twice")


@pytest.mark.parametrize("field,value", [("p_full", 1.5), ("p_partial", -0.1), ("p_deny", float("nan")), ("top_prob", 2.0)])
def test_a_first_token_probability_outside_0_to_1_is_refused(folder, field, value):
    path = folder / "policy_firsttoken_results.jsonl"
    rows = read(path)
    rows[0][field] = value
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")        # json writes NaN as NaN, and reads it back
    load_error(folder, rf"line 1.*{field}")


def test_first_token_probabilities_that_sum_above_one_are_refused(folder):
    edit_rows(folder / "policy_firsttoken_results.jsonl", lambda rows: rows[0].update(p_full=0.9, p_partial=0.9))
    load_error(folder, r"line 1.*sum")


def test_a_top_outcome_that_does_not_match_its_probability_is_refused(folder):
    edit_rows(folder / "policy_firsttoken_results.jsonl", lambda rows: rows[0].update(top_outcome="deny"))
    load_error(folder, r"line 1.*top_outcome 'deny'")


def test_a_first_token_row_made_with_the_other_order_is_refused(folder):
    edit_rows(folder / "policy_firsttoken_results.jsonl", lambda rows: rows[0].update(order="reversed"))
    load_error(folder, r"line 1.*prompt hash differs")


def test_a_first_token_row_with_another_plain_outcome_is_refused(folder):
    edit_rows(folder / "policy_firsttoken_results.jsonl", lambda rows: rows[0].update(plain="deny"))
    load_error(folder, r"line 1.*plain outcome 'deny' differs")


def test_a_case_sentence_whose_first_token_rows_disagree_on_the_top_token_is_refused(folder):
    def flip(rows):
        row = next(r for r in rows if (r["system"], r["order"], r["case_id"]) == (LARGE, "original", 10))
        row.update(top_token="full", top_token_id=104, top_outcome="full", p_full=0.95, p_deny=0.02, top_prob=0.95)
    edit_rows(folder / "policy_firsttoken_results.jsonl", flip)
    sm_data = sm.load(folder, cases_run=N)
    with pytest.raises(UserError, match=r"same sentence.*\[1, 10\]|\[1, 10\].*same sentence"):
        sm.render_all(sm_data)


def test_cases_run_outside_the_file_is_refused(folder):
    with pytest.raises(UserError, match="--cases-run 0 is outside"):
        sm.load(folder, cases_run=0)


# ---- the numbers ----------------------------------------------------------------------------------

def test_accuracy_counts_of_the_fixture(data):
    cases = data.cases
    right = lambda rows, ids=None: sum(rows[i]["correct"] for i in (range(N) if ids is None else ids))      # noqa: E731
    assert right(data.reason[LARGE]) == 10 and right(data.reason[SMALL]) == 7
    assert right(data.one[LARGE]) == 7 and right(data.one[SMALL]) == 5
    assert right(data.reason[LARGE], NON_FULL) == 5 and right(data.reason[SMALL], NON_FULL) == 3
    assert sum(1 for c in cases if c["plain"] == "full") == 5


def test_reason_block_states_the_accuracy_rows_with_wilson_intervals(blocks):
    block = blocks["reason first"]
    lo, hi = wilson_interval(10, 12)
    assert f"| 10 | 83.3% | {100 * lo:.1f} to {100 * hi:.1f} |" in block
    lo, hi = wilson_interval(5, 12)
    assert f"| Always `full` (not a model) | 12 | 5 | 41.7% | {100 * lo:.1f} to {100 * hi:.1f} |" in block


def test_reason_block_gives_the_distinct_sentence_count_beside_each_count(blocks):
    block = blocks["reason first"]
    assert "12 cases, 10 distinct case sentences" in block
    assert "7 of the cases (5 distinct sentences) need `partial` or `deny`" in block
    lo, hi = wilson_interval(8, 10)
    assert f"| 10 | 8 | 80.0% | {100 * lo:.1f} to {100 * hi:.1f} |" in block         # 1.7B reason first, all sentences
    lo, hi = wilson_interval(3, 5)
    assert f"| 5 | 3 | 60.0% | {100 * lo:.1f} to {100 * hi:.1f} |" in block          # 1.7B reason first, non-full sentences


def test_reason_block_reports_the_loss_on_the_cases_that_require_full(blocks):
    block = blocks["reason first"]
    row = next(line for line in block.splitlines() if line.startswith("| Qwen3-0.6B, reason first |"))
    assert "4 of 5" in row                                     # id 9 answered partial: 4 of the 5 full cases are right
    one = next(line for line in block.splitlines() if line.startswith("| Qwen3-0.6B, one word |"))
    assert "5 of 5" in one


def test_reason_block_reports_the_pairs_for_p4_and_p5(blocks):
    block = blocks["reason first"]
    # 1.7B: non-full cases right with the reason prompt {1,2,7,8,10}, with one word {1,10}: both 2, only reason 3, only one word 0, neither 2
    assert "| Qwen3-1.7B | 7 cases | 2 | 3 | 0 | 2 | 0.125 |" in block
    assert "| Qwen3-1.7B | 5 sentences | 1 | 2 | 0 | 2 | 0.250 |" in block
    # 0.6B: reason right on {2,3,8}, one word on none
    assert "| Qwen3-0.6B | 7 cases | 0 | 3 | 0 | 4 | 0.125 |" in block
    assert "| Qwen3-0.6B | 5 sentences | 0 | 2 | 0 | 3 | 0.250 |" in block


def test_reason_block_prints_each_decision_with_its_numbers(blocks):
    block = blocks["reason first"]
    assert "**P4 NOT SUPPORTED.**" in block and "**P5 NOT SUPPORTED.**" in block and "**P6 NOT SUPPORTED.**" in block
    p4 = next(line for line in block.splitlines() if line.startswith("**P4"))
    assert "5 of 7" in p4 and "2 of 7" in p4 and "p = 0.125" in p4 and "one-sided" in p4 and "alpha 0.05" in p4
    p6 = next(line for line in block.splitlines() if line.startswith("**P6"))
    lo = 100 * wilson_interval(10, 12)[0]
    assert "10 of 12" in p6 and f"{lo:.1f}" in p6 and "76.0%" in p6


def test_reason_block_says_which_reading_each_conclusion_rests_on(blocks):
    block = blocks["reason first"]
    assert block.count("on neither reading") == 3            # in the fixture none of the three can be supported


def test_the_smallest_p_that_the_discordant_sentences_could_give_is_stated(blocks):
    assert "smallest p that any split could give is 0.250" in blocks["reason first"]       # 2 discordant sentences: 1/4


def test_reason_block_counts_the_errors_by_kind(blocks):
    block = blocks["reason first"]
    assert "| Qwen3-0.6B | `deny` | `full` | 2 | 1 |" in block          # ids 1 and 10, one sentence
    assert "| Qwen3-0.6B | `deny` | `partial` | 1 | 1 |" in block
    assert "| Qwen3-0.6B | `partial` | `full` | 1 | 1 |" in block
    assert "| Qwen3-0.6B | `full` | `partial` | 1 | 1 |" in block
    assert "| Qwen3-1.7B | `partial` | `deny` | 1 | 1 |" in block
    assert "| Qwen3-1.7B | `deny` | no outcome | 1 | 1 |" in block


def test_reason_block_counts_replies_without_an_answer_line_and_those_cut_at_the_limit(blocks):
    block = blocks["reason first"]
    assert "| Qwen3-1.7B, reason first | 12 | 1 | 1 | 0 |" in block       # id 5: no Answer line, cut at 256 tokens
    assert "| Qwen3-0.6B, reason first | 12 | 0 | 0 | 0 |" in block


def test_the_first_word_reading_is_counted_where_it_differs_from_the_answer_line(folder):
    def change(rows):
        r = next(r for r in rows if r["system"] == SMALL and r["case_id"] == 0)
        r["reply"] = "Full refund rules apply.\nAnswer: partial"
        r.update(parsed="partial", correct=False, first_word="full")
    edit_rows(folder / "policy_reason_results.jsonl", change)
    block = sm.render_all(sm.load(folder, cases_run=N))["reason first"]
    assert "| Qwen3-0.6B, reason first | 12 | 0 | 0 | 1 |" in block


def test_first_token_statistics_over_the_non_full_cases(data):
    s = sm.first_token_stats(data.first[(LARGE, "original")], NON_FULL)
    assert s.n == 7 and s.mean_full == pytest.approx((5 * 0.9 + 2 * 0.02) / 7)
    assert s.mean_partial == pytest.approx((5 * 0.06 + 2 * 0.03) / 7) and s.mean_deny == pytest.approx((5 * 0.03 + 2 * 0.95) / 7)
    assert (s.top_full, s.top_other, s.top_none) == (5, 2, 0) and s.non_outcome_tokens == {}
    r = sm.first_token_stats(data.first[(SMALL, "reversed")], NON_FULL)
    assert (r.top_full, r.top_other, r.top_none) == (6, 0, 1) and r.non_outcome_tokens == {"den": 1}


def test_first_token_statistics_over_distinct_sentences(data):
    groups = sm.sentence_groups(data.cases)
    non_full = [ids for ids in groups.values() if data.cases[ids[0]]["plain"] != "full"]
    s = sm.first_token_sentence_stats(data.first[(LARGE, "original")], non_full)
    assert s.n == 5 and s.mean_full == pytest.approx((4 * 0.9 + 0.02) / 5) and (s.top_full, s.top_other, s.top_none) == (4, 1, 0)


def test_first_token_block_has_both_orders_for_both_models(blocks):
    block = blocks["first token"]
    for system in ("Qwen3-0.6B", "Qwen3-1.7B"):
        for order in ("original", "reversed"):
            assert f"| {system} | {order} |" in block
    row = next(line for line in block.splitlines() if line.startswith("| Qwen3-1.7B | original |") and "of 7" in line)
    assert f"{(5 * 0.9 + 2 * 0.02) / 7:.4f}" in row and "5 of 7 (71.4%)" in row and "2 of 7" in row
    assert "0.9900" in row                                      # mean p(full) on the cases that require full


def test_first_token_block_reports_a_top_token_that_is_not_an_outcome_word_apart_from_full(blocks):
    block = blocks["first token"]
    row = next(line for line in block.splitlines() if line.startswith("| Qwen3-0.6B | reversed |") and "of 7" in line)
    assert "6 of 7" in row and "1 of 7" in row
    assert "`den` 1" in block and "not an outcome word" in block


def test_first_token_block_gives_the_distinct_sentence_table(blocks):
    block = blocks["first token"]
    assert "### The same over distinct sentences (5 sentences need `partial` or `deny`)" in block
    row = next(line for line in block.splitlines() if line.startswith("| Qwen3-1.7B | original |") and "of 5" in line)
    assert f"{(4 * 0.9 + 0.02) / 5:.4f}" in row and "4 of 5 (80.0%)" in row and "1 of 5 (20.0%)" in row


def test_the_replies_block_shows_five_sentences_per_model_verbatim_with_the_deciding_rule(blocks):
    block = blocks["replies read"]
    assert block.count("#### ") == 2
    assert "| 1 | `deny` | R5 |" in block and "| 7 | `partial` | R4 |" in block
    assert "R5 applies, because the customer cancelled and so" in block               # the cut reply, verbatim
    assert "`**Rule that applies:** R4\\nAnswer: partial`" in block


def test_the_replies_block_lists_the_rules_each_reply_names(blocks):
    block = blocks["replies read"]
    assert "| 5 | `deny` | R5 | no outcome word | no | R5 | yes |" in block      # the cut reply: names R5, has no answer
    assert "| 3 | `partial` | R4 | `deny` | no | R4 | no |" in block             # right rule named, wrong word


def test_the_replies_block_says_how_the_sentences_were_picked(blocks):
    block = blocks["replies read"]
    assert "chosen by case id, before any reply was read" in block
    assert "first 5 distinct case sentences" in block and "lowest case id" in block and "not a random sample" in block


# ---- the results file ---------------------------------------------------------------------------

def test_every_block_has_its_own_marker_pair_and_the_script_name(blocks):
    for name, text in blocks.items():
        lines = text.splitlines()
        assert lines[0] == sm.begin_marker(name) and lines[-1] == sm.end_marker(name)
        assert "policy_reason_summary.py" in lines[0]
    assert set(blocks) == set(sm.BLOCKS)


def test_blocks_are_the_same_on_every_run(data):
    assert sm.render_all(data) == sm.render_all(data)


def test_main_writes_a_new_file_and_check_accepts_it(folder, tmp_path, capsys):
    out = tmp_path / "RESULTS_policy_reason.md"
    assert sm.main(["--data-dir", str(folder), "--out", str(out), "--cases-run", str(N)]) == 0
    text = out.read_text()
    assert all(sm.begin_marker(b) in text and sm.end_marker(b) in text for b in sm.BLOCKS)
    assert sm.main(["--data-dir", str(folder), "--out", str(out), "--cases-run", str(N), "--check"]) == 0
    assert "matches a fresh recomputation" in capsys.readouterr().out


def test_main_keeps_the_text_outside_the_markers_when_it_rewrites(folder, tmp_path):
    out = tmp_path / "RESULTS_policy_reason.md"
    args = ["--data-dir", str(folder), "--out", str(out), "--cases-run", str(N)]
    assert sm.main(args) == 0
    out.write_text(out.read_text() + "\nA note written by hand.\n", encoding="utf-8")
    assert sm.main(args) == 0
    assert out.read_text().endswith("\nA note written by hand.\n")


def test_check_fails_when_a_number_in_a_block_was_edited(folder, tmp_path, capsys):
    out = tmp_path / "RESULTS_policy_reason.md"
    args = ["--data-dir", str(folder), "--out", str(out), "--cases-run", str(N)]
    assert sm.main(args) == 0
    out.write_text(out.read_text().replace("83.3%", "93.3%", 1), encoding="utf-8")
    assert sm.main(args + ["--check"]) == 1
    assert "was edited or is out of date" in capsys.readouterr().err


def test_check_fails_when_a_result_row_is_missing_and_names_the_model_and_case(folder, tmp_path, capsys):
    out = tmp_path / "RESULTS_policy_reason.md"
    args = ["--data-dir", str(folder), "--out", str(out), "--cases-run", str(N)]
    assert sm.main(args) == 0
    edit_rows(folder / "policy_reason_results.jsonl", lambda rows: rows.remove(next(r for r in rows if r["system"] == SMALL and r["case_id"] == 11)))
    capsys.readouterr()
    assert sm.main(args + ["--check"]) == 1
    err = capsys.readouterr().err
    assert "qwen3-0.6b" in err and "[11]" in err


def test_check_fails_when_the_results_file_does_not_exist(folder, tmp_path, capsys):
    assert sm.main(["--data-dir", str(folder), "--out", str(tmp_path / "none.md"), "--cases-run", str(N), "--check"]) == 1
    assert "results file not found" in capsys.readouterr().err


def test_check_refuses_a_file_without_the_marker_pairs(folder, tmp_path, capsys):
    out = tmp_path / "RESULTS_policy_reason.md"
    out.write_text("# hand-written only\n", encoding="utf-8")
    assert sm.main(["--data-dir", str(folder), "--out", str(out), "--cases-run", str(N), "--check"]) == 1
    assert "does not hold the two markers" in capsys.readouterr().err
    assert out.read_text() == "# hand-written only\n"


def test_main_does_not_write_when_a_row_is_bad(folder, tmp_path, capsys):
    out = tmp_path / "RESULTS_policy_reason.md"
    edit_rows(folder / "policy_reason_results.jsonl", lambda rows: rows[0].update(plain="deny"))
    assert sm.main(["--data-dir", str(folder), "--out", str(out), "--cases-run", str(N)]) == 1
    assert not out.exists() and "plain outcome" in capsys.readouterr().err


def test_help_names_the_default_output_file(capsys):
    with pytest.raises(SystemExit):
        sm.main(["--help"])
    assert "RESULTS_policy_reason.md" in capsys.readouterr().out


# ---- the real files -----------------------------------------------------------------------------

def test_the_real_rows_have_the_plans_counts():
    d = sm.load(sm.DATA_DIR)
    assert len(d.cases) == 150 and sum(c["plain"] == "full" for c in d.cases) == 114
    assert len(sm.sentence_groups(d.cases)) == 81
    non_full = [ids for ids in sm.sentence_groups(d.cases).values() if d.cases[ids[0]]["plain"] != "full"]
    assert len(non_full) == 10 and sum(len(ids) for ids in non_full) == 36
    assert {k: len(v) for k, v in d.first.items()} == {(s, o): 150 for s in (SMALL, LARGE) for o in ("original", "reversed")}


def test_the_real_deciding_rule_agrees_with_the_plain_outcome_on_every_case():
    d = sm.load(sm.DATA_DIR)
    assert all(sm.RULE_OUTCOME[sm.deciding_rule(c)] == c["plain"] for c in d.cases)


def test_the_committed_results_file_is_current():
    """The blocks in data/results/RESULTS_policy_reason.md are what the committed rows give."""
    if another_process_is_writing(sm.DATA_DIR / "policy_llm_results.jsonl"):
        pytest.skip("policy_llm_hosted.py is appending to policy_llm_results.jsonl; run this check again after it ends")
    assert sm.main(["--check"]) == 0


def test_the_committed_results_file_says_which_hypotheses_held_and_which_did_not():
    text = sm.DEFAULT_OUT.read_text(encoding="utf-8")
    for name in ("P4", "P5", "P6"):
        assert f"**{name} SUPPORTED.**" in text or f"**{name} NOT SUPPORTED.**" in text


def test_counts_of_one_are_not_pluralised():
    assert sm.count_noun(1, "discordant pair") == "1 discordant pair"
    assert sm.count_noun(0, "discordant pair") == "0 discordant pairs" and sm.count_noun(22, "pair") == "22 pairs"


def edit_rows_where(path: Path, keep):
    jsonl(path, [r for r in read(path) if keep(r)])


def test_one_discordant_pair_is_written_in_the_singular(folder):
    keep = 7              # ids 0 to 6: for Qwen3-1.7B the non-full cases are 1, 2, 3, 5; only case 2 is right with reason first alone
    for name in ("policy_llm_results.jsonl", "policy_reason_results.jsonl", "policy_firsttoken_results.jsonl"):
        edit_rows_where(folder / name, lambda r: r.get("provider") is None and r["case_id"] < keep)
    p4 = next(line for line in sm.render_all(sm.load(folder, cases_run=keep))["reason first"].splitlines() if line.startswith("**P4"))
    assert "p = 0.500 on 1 discordant pair (1 right only with the reason-first prompt, 0 only with the one-word prompt)" in p4
