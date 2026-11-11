"""Tests for score_summaries.py: every generated summary scored sentence by sentence against its article.

The scorer model needs torch and a 1.4 GB download, so these tests use a fake scorer with the same
interface (one word is one token). Running the real model is described in docs/ncm_faithfulness_notes.md,
section 4.1. Two tests read the committed summary files, to keep the sentence rule honest on the real data.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

import score_faithfulness as sf
import score_summaries as ss
from ncm_generate import UserError
from qwen_generate import article_hash

ROOT = Path(__file__).parent
SCRIPT = ROOT / "score_summaries.py"
RESULTS = ROOT / "data" / "results" / "26_ncm_faithfulness"
THRESHOLD = 0.07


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


def fake_scorer(rule=None, max_len=512):
    """One word is one token. `rule(chunk, claim)` is p(supported); the default is 0.9 when the claim is a
    substring of the chunk and 0.01 otherwise."""
    rule = rule or (lambda chunk, claim: 0.9 if claim in chunk else 0.01)
    calls = []

    def prob(chunk, claim):
        calls.append((chunk, claim))
        return rule(chunk, claim)

    scorer = sf.Scorer(count_tokens=lambda t: len(t.split()), pair_length=lambda c, k: len(c.split()) + len(k.split()) + 3,
                       prob_supported=prob, max_len=max_len, label="fake")
    return scorer, calls


# ---- the sentence rule ----------------------------------------------------------------------

ABBREVIATIONS = ["Dr.", "Mr.", "Mrs.", "Ms.", "St.", "Jr.", "Sr.", "Prof.", "vs.", "etc.", "Gen.", "Lt.", "Col.",
                 "Sgt.", "Rev.", "Hon."]


@pytest.mark.parametrize("abbr", ABBREVIATIONS)
def test_a_piece_ending_in_a_known_abbreviation_joins_the_next_piece(abbr):
    text = f"The speaker was {abbr} Waleed Abdalati of Colorado."
    assert len(sf.split_units(text)) == 2                 # the old splitter cuts after the abbreviation
    assert ss.summary_sentences(text) == [text]


def test_dr_alone_is_not_a_claim():
    got = ss.summary_sentences("Dr. Waleed Abdalati warns that data access matters.")
    assert got == ["Dr. Waleed Abdalati warns that data access matters."]


def test_a_single_capital_letter_and_a_period_joins_the_next_piece():
    text = "The author J. K. Rowling wrote the book."
    assert len(sf.split_units(text)) == 3
    assert ss.summary_sentences(text) == [text]


def test_a_chain_of_abbreviation_pieces_becomes_one_sentence():
    text = "Prof. J. Smith, Jr. Brown spoke."
    assert ss.summary_sentences(text) == [text]


def test_a_piece_that_starts_with_a_lowercase_letter_joins_the_previous_piece():
    # NCM document 60: a stray full stop in the middle of a sentence
    text = "A man has died after his train hit by a train in St Gallen, German police. police say."
    assert len(sf.split_units(text)) == 2
    assert ss.summary_sentences(text) == [text]


def test_a_piece_after_an_ellipsis_joins_the_previous_piece_even_in_capitals():
    text = "She prepares to debut new material on Later... With Jools Holland."       # reference, document 65
    assert len(sf.split_units(text)) == 2
    assert ss.summary_sentences(text) == [text]


def test_two_real_sentences_stay_two():
    text = "The union elected a leader. The vote was close."
    assert ss.summary_sentences(text) == ["The union elected a leader.", "The vote was close."]


def test_a_sentence_ending_in_a_word_that_only_looks_like_an_abbreviation_is_not_merged():
    text = "The dentist is called Stan. He lives here."
    assert ss.summary_sentences(text) == ["The dentist is called Stan.", "He lives here."]


def test_a_final_abbreviation_with_nothing_after_it_stays_a_sentence_of_its_own():
    assert ss.summary_sentences("He met Dr.") == ["He met Dr."]


def test_a_first_piece_that_starts_in_lowercase_has_nothing_to_join_and_stays():
    assert ss.summary_sentences("police say. The man died.") == ["police say.", "The man died."]


def test_empty_and_blank_summaries_have_no_sentences():
    assert ss.summary_sentences("") == []
    assert ss.summary_sentences("   \n ") == []


def test_the_sentence_is_the_text_with_one_space_where_the_pieces_met():
    assert ss.summary_sentences("Dr.  Smith   spoke.") == ["Dr. Smith   spoke."]


def test_split_units_itself_is_unchanged_by_the_rule():
    # the validated scores were made with split_units; the rule lives in summary_sentences
    assert [u for u, _ in sf.split_units("Dr. Smith spoke.")] == ["Dr.", "Smith spoke."]


def committed_rows():
    rows = []
    for name in ("ncm", "qwen", "reference"):
        for line in (RESULTS / f"{name}_summaries.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                row.setdefault("system", "ncm")
                rows.append(row)
    return rows


def test_on_the_committed_files_nine_summaries_split_under_the_old_splitter_and_none_under_the_rule():
    rows = committed_rows()
    assert len(rows) == 400
    split = {(r["system"], r["index"]) for r in rows if len(sf.split_units(r["summary"])) > 1}
    assert split == {("ncm", 32), ("ncm", 60), ("ncm", 87), ("qwen3-0.6b", 16), ("qwen3-1.7b", 16),
                     ("qwen3-0.6b", 57), ("qwen3-0.6b", 64), ("qwen3-1.7b", 65), ("reference", 65)}
    assert [(r["system"], r["index"]) for r in rows if len(ss.summary_sentences(r["summary"])) != 1] == []


# ---- scoring one summary --------------------------------------------------------------------

def row(system="ncm", index=0, summary="The cat sat.", article="The cat sat. It was warm. The dog ran."):
    return {"system": system, "index": index, "summary": summary, "article": article,
            "article_sha256": article_hash(article)}


def test_a_supported_one_sentence_summary_gets_its_score_and_is_not_unsupported():
    scorer, _ = fake_scorer()
    rec = ss.score_summary(row(), scorer, THRESHOLD)
    assert (rec["system"], rec["index"], rec["n_sentences"]) == ("ncm", 0, 1)
    assert rec["sentences"][0]["text"] == "The cat sat."
    assert rec["p_min"] == 0.9 and rec["unsupported"] is False and rec["unsupported_at_0.5"] is False
    assert rec["flag"] == "" and rec["article_sha256"] == article_hash(row()["article"])
    assert "article" not in rec            # the article text is in ncm_summaries.jsonl, not repeated here


def test_a_summary_is_unsupported_when_any_sentence_is_below_the_threshold():
    scorer, _ = fake_scorer(rule=lambda chunk, claim: 0.9 if "cat" in claim else 0.02)
    rec = ss.score_summary(row(summary="The cat sat. The dog ran."), scorer, THRESHOLD)
    assert [s["p_max"] for s in rec["sentences"]] == [0.9, 0.02]
    assert rec["n_sentences"] == 2 and rec["p_min"] == 0.02
    assert rec["unsupported"] is True and rec["unsupported_at_0.5"] is True


def test_the_two_thresholds_give_two_flags():
    scorer, _ = fake_scorer(rule=lambda chunk, claim: 0.3)
    rec = ss.score_summary(row(), scorer, THRESHOLD)
    assert rec["unsupported"] is False and rec["unsupported_at_0.5"] is True


def test_a_score_exactly_at_the_threshold_is_unsupported_like_the_validated_scorer():
    # score_faithfulness.predict calls a claim supported only when p is strictly above the threshold
    scorer, _ = fake_scorer(rule=lambda chunk, claim: 0.07)
    assert ss.score_summary(row(), scorer, 0.07)["unsupported"] is True
    scorer, _ = fake_scorer(rule=lambda chunk, claim: 0.0701)
    assert ss.score_summary(row(), scorer, 0.07)["unsupported"] is False


def test_an_empty_summary_is_unsupported_flagged_and_never_sent_to_the_model():
    scorer, calls = fake_scorer()
    rec = ss.score_summary(row(summary="   "), scorer, THRESHOLD)
    assert calls == []
    assert rec["flag"] == "empty_summary" and rec["n_sentences"] == 0
    assert rec["p_min"] == 0.0 and rec["unsupported"] is True and rec["unsupported_at_0.5"] is True


def test_the_merged_sentence_is_what_the_model_reads_not_the_fragment():
    scorer, calls = fake_scorer()
    ss.score_summary(row(summary="Dr. Smith spoke.", article="Dr. Smith spoke. Then he left."), scorer, THRESHOLD)
    assert {claim for _, claim in calls} == {"Dr. Smith spoke."}


def test_a_claim_that_leaves_no_room_for_the_article_is_refused_not_cut():
    scorer, _ = fake_scorer(max_len=64)
    with pytest.raises(sf.InputTooLong):
        ss.score_summary(row(summary=" ".join(f"w{i}" for i in range(60)) + "."), scorer, THRESHOLD)


# ---- reading the three summary files --------------------------------------------------------

def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def make_files(tmp_path, n=3, qwen_systems=("qwen3-0.6b", "qwen3-1.7b")):
    arts = [{"index": i, "article": f"article {i} text. more text.", "summary": f"ncm {i}.", "seconds": 1.0}
            for i in range(n)]
    qwen = [{"system": s, "index": i, "summary": f"{s} says {i}.", "summary_tokens": 5, "hit_token_limit": False,
             "article_sha256": article_hash(arts[i]["article"])} for i in range(n) for s in qwen_systems]
    ref = [{"system": "reference", "index": i, "summary": f"ref {i}.", "summary_tokens": 4, "hit_token_limit": False,
            "article_sha256": article_hash(arts[i]["article"])} for i in range(n)]
    paths = (tmp_path / "ncm.jsonl", tmp_path / "qwen.jsonl", tmp_path / "ref.jsonl")
    for p, rows in zip(paths, (arts, qwen, ref)):
        write_jsonl(p, rows)
    return paths


def test_read_summaries_gives_one_row_per_system_and_document_document_by_document(tmp_path):
    rows = ss.read_summaries(*make_files(tmp_path))
    assert len(rows) == 12
    assert [(r["index"], r["system"]) for r in rows[:5]] == [(0, "ncm"), (0, "qwen3-0.6b"), (0, "qwen3-1.7b"),
                                                            (0, "reference"), (1, "ncm")]
    assert all(r["article"] == f"article {r['index']} text. more text." for r in rows)
    assert rows[0]["summary"] == "ncm 0." and rows[3]["summary"] == "ref 0."


def test_read_summaries_honours_start_and_end(tmp_path):
    rows = ss.read_summaries(*make_files(tmp_path, n=5), start=1, end=3)
    assert sorted({r["index"] for r in rows}) == [1, 2] and len(rows) == 8


def test_a_system_that_read_other_text_is_refused_naming_system_and_document(tmp_path):
    ncm, qwen, ref = make_files(tmp_path)
    rows = [json.loads(line) for line in qwen.read_text().splitlines()]
    rows[3]["article_sha256"] = "0" * 16
    write_jsonl(qwen, rows)
    with pytest.raises(UserError, match=r"qwen3-1.7b.*document 1.*different text"):
        ss.read_summaries(ncm, qwen, ref)


def test_a_missing_summary_is_refused_naming_the_system_and_the_document(tmp_path):
    ncm, qwen, ref = make_files(tmp_path)
    write_jsonl(ref, [json.loads(line) for line in ref.read_text().splitlines()][:2])
    with pytest.raises(UserError, match=r"reference.*missing 2"):
        ss.read_summaries(ncm, qwen, ref)


def test_a_repeated_row_a_damaged_line_and_a_missing_file_are_refused(tmp_path):
    ncm, qwen, ref = make_files(tmp_path)
    first = qwen.read_text().splitlines()[0]
    qwen.write_text(qwen.read_text() + first + "\n", encoding="utf-8")
    with pytest.raises(UserError, match="appears twice"):
        ss.read_summaries(ncm, qwen, ref)
    ncm, qwen, ref = make_files(tmp_path)
    ref.write_text(ref.read_text() + "{not json\n", encoding="utf-8")
    with pytest.raises(UserError, match=r"ref.jsonl line 4"):
        ss.read_summaries(ncm, qwen, ref)
    with pytest.raises(UserError, match="not found"):
        ss.read_summaries(tmp_path / "nope.jsonl", qwen, ref)


def test_an_unknown_system_in_the_qwen_file_is_refused(tmp_path):
    ncm, qwen, ref = make_files(tmp_path)
    rows = [json.loads(line) for line in qwen.read_text().splitlines()]
    rows[0]["system"] = "gpt-9"
    write_jsonl(qwen, rows)
    with pytest.raises(UserError, match="gpt-9"):
        ss.read_summaries(ncm, qwen, ref)


# ---- the loop -------------------------------------------------------------------------------

def test_score_all_writes_and_flushes_one_json_line_and_one_log_line_per_row():
    scorer, _ = fake_scorer()
    sink, log = Recorder(), Recorder()
    rows = [row(index=i) for i in range(3)]
    res = ss.score_all(rows, scorer, sink, log, THRESHOLD)
    assert len(res.records) == 3 and res.skipped == []
    assert len(sink.lines) == 3 and [json.loads(x)["index"] for x in sink.lines] == [0, 1, 2]
    per_row = [x for x in log.lines if x.startswith("[")]
    assert len(per_row) == 3 and per_row[0].startswith("[1/3] ncm doc 0")
    assert "p_min 0.900" in per_row[0] and "supported" in per_row[0]
    # every write is followed by a flush before the next write
    kinds = [k for k, _ in sink.events]
    assert kinds == ["write", "flush"] * 3


def test_score_all_skips_a_row_that_cannot_be_scored_and_says_which():
    scorer, _ = fake_scorer(max_len=64)
    long_claim = " ".join(f"w{i}" for i in range(60)) + "."
    sink, log = Recorder(), Recorder()
    res = ss.score_all([row(index=0, summary=long_claim), row(index=1)], scorer, sink, log, THRESHOLD)
    assert [r["index"] for r in res.records] == [1]
    assert res.skipped == [("ncm", 0)]
    assert any(x.startswith("SKIP ncm doc 0:") for x in log.lines)


# ---- the command line, with a fake scorer ---------------------------------------------------

def make_validation(tmp_path, threshold=THRESHOLD):
    path = tmp_path / "validation.json"
    path.write_text(json.dumps({"threshold": threshold}), encoding="utf-8")
    return path


def run_main(tmp_path, extra=(), files=None, precondition=None, scorer=None, out=None):
    ncm, qwen, ref = files or make_files(tmp_path)
    out = out or tmp_path / "scores.jsonl"
    log = Recorder()
    seen = []

    def default_precondition(validation, notes):
        seen.append((validation, notes))
        return "Decision 2.3: USABLE. (fake)"

    scorer = scorer or fake_scorer()[0]
    code = ss.main(["--articles", str(ncm), "--qwen", str(qwen), "--reference", str(ref), "--out", str(out),
                    "--validation", str(make_validation(tmp_path)), *extra],
                   loader=lambda args: scorer, log=log, precondition=precondition or default_precondition)
    return code, log, out, seen


def test_main_scores_every_pair_writes_meta_and_prints_the_decision_line_first(tmp_path):
    code, log, out, seen = run_main(tmp_path)
    assert code == 0
    assert log.lines[0] == "Decision 2.3: USABLE. (fake)" and len(seen) == 1
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(rows) == 12 and len({(r["system"], r["index"]) for r in rows}) == 12
    meta = json.loads(out.with_suffix(".meta.json").read_text())
    run = meta["runs"][-1]
    assert run["threshold"] == THRESHOLD and run["sensitivity_threshold"] == 0.5
    assert run["scored"] == 12 and run["skipped"] == 0 and run["model"] == "fake"
    assert any(x.startswith("ncm: ") and "unsupported" in x for x in log.lines)       # a per-system report
    assert any("more than one sentence" in x for x in log.lines)


def test_main_resume_scores_only_what_is_missing_and_a_second_resume_does_nothing(tmp_path):
    files = make_files(tmp_path)
    code, _, out, _ = run_main(tmp_path, ["--n", "1"], files=files)
    assert code == 0 and len(out.read_text().splitlines()) == 4
    code, log, _, _ = run_main(tmp_path, ["--resume"], files=files)
    assert code == 0 and len(out.read_text().splitlines()) == 12
    before = out.read_bytes()
    code, log, _, _ = run_main(tmp_path, ["--resume"], files=files, scorer=None)
    assert code == 0 and out.read_bytes() == before
    assert any("nothing to do" in x for x in log.lines)


def test_main_refuses_to_overwrite_without_resume(tmp_path, capsys):
    files = make_files(tmp_path)
    run_main(tmp_path, ["--n", "1"], files=files)
    before = (tmp_path / "scores.jsonl").read_bytes()
    code, _, out, _ = run_main(tmp_path, files=files)
    assert code == 1 and "already exists" in capsys.readouterr().err and out.read_bytes() == before


def test_main_stops_when_the_precondition_fails_and_loads_nothing(tmp_path, capsys):
    def refuse(validation, notes):
        raise UserError("the scorer is not usable here; stop the plan at task 2.3")

    loaded = []
    ncm, qwen, ref = make_files(tmp_path)
    code = ss.main(["--articles", str(ncm), "--qwen", str(qwen), "--reference", str(ref),
                    "--out", str(tmp_path / "s.jsonl"), "--validation", str(make_validation(tmp_path))],
                   loader=lambda a: loaded.append(a), log=Recorder(), precondition=refuse)
    assert code == 1 and loaded == [] and not (tmp_path / "s.jsonl").exists()
    assert capsys.readouterr().err.strip() == "error: the scorer is not usable here; stop the plan at task 2.3"


def test_main_rejects_end_with_n_and_an_unknown_system_and_a_bad_range(tmp_path, capsys):
    assert run_main(tmp_path, ["--end", "2", "--n", "1"])[0] == 1
    assert "give --end or --n, not both" in capsys.readouterr().err
    assert run_main(tmp_path, ["--end", "7"], out=tmp_path / "b.jsonl")[0] == 1
    assert "no article for document" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        run_main(tmp_path, ["--system", "gpt-9"], out=tmp_path / "c.jsonl")


def test_main_with_a_system_filter_scores_only_that_system(tmp_path):
    code, _, out, _ = run_main(tmp_path, ["--system", "reference", "--system", "ncm"])
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert code == 0 and {r["system"] for r in rows} == {"ncm", "reference"} and len(rows) == 6


def test_main_exits_1_when_a_row_was_skipped(tmp_path):
    scorer, _ = fake_scorer(max_len=64)
    files = make_files(tmp_path)
    rows = [json.loads(line) for line in files[2].read_text().splitlines()]
    rows[1]["summary"] = " ".join(f"w{i}" for i in range(60)) + "."
    write_jsonl(files[2], rows)
    code, log, out, _ = run_main(tmp_path, files=files, scorer=scorer)
    assert code == 1 and any(x.startswith("SKIP reference doc 1:") for x in log.lines)
    assert len(out.read_text().splitlines()) == 11


# ---- the acceptance check -------------------------------------------------------------------

def scored_file(tmp_path, **kw):
    files = make_files(tmp_path)
    code, _, out, _ = run_main(tmp_path, files=files, **kw)
    assert code == 0
    return files, out


def test_check_accepts_a_complete_file(tmp_path):
    (ncm, qwen, ref), out = scored_file(tmp_path)
    msg = ss.check_scores(out, ncm, qwen, ref, THRESHOLD)
    assert msg == "scores.jsonl holds one row for each of 12 (system, document) pairs: 4 systems, 3 documents, 0 to 2"


def test_check_names_a_missing_pair(tmp_path):
    (ncm, qwen, ref), out = scored_file(tmp_path)
    lines = out.read_text().splitlines()
    out.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(UserError, match=r"missing.*reference doc 2"):
        ss.check_scores(out, ncm, qwen, ref, THRESHOLD)


def test_check_names_a_repeated_pair_and_an_unknown_pair(tmp_path):
    (ncm, qwen, ref), out = scored_file(tmp_path)
    lines = out.read_text().splitlines()
    out.write_text("\n".join(lines + [lines[0]]) + "\n", encoding="utf-8")
    with pytest.raises(UserError, match=r"ncm doc 0.*twice"):
        ss.check_scores(out, ncm, qwen, ref, THRESHOLD)
    extra = json.loads(lines[0])
    extra["index"] = 9
    out.write_text("\n".join(lines + [json.dumps(extra)]) + "\n", encoding="utf-8")
    with pytest.raises(UserError, match=r"extra.*ncm doc 9"):
        ss.check_scores(out, ncm, qwen, ref, THRESHOLD)


def test_check_of_a_range_or_a_system_ignores_rows_outside_it(tmp_path):
    (ncm, qwen, ref), out = scored_file(tmp_path)
    assert "one row for each of 4 (system, document) pairs: 4 systems, 1 document, 2 to 2" in \
        ss.check_scores(out, ncm, qwen, ref, THRESHOLD, start=2, end=3)
    assert "one row for each of 3 (system, document) pairs: 1 system, 3 documents, 0 to 2" in \
        ss.check_scores(out, ncm, qwen, ref, THRESHOLD, systems=["reference"])


def test_check_of_a_range_still_finds_a_wrong_row_inside_it_and_a_missing_one(tmp_path):
    (ncm, qwen, ref), out = scored_file(tmp_path)
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    rows[8]["p_min"] = 0.5            # ncm doc 2: four systems per document, so rows 8 to 11
    write_jsonl(out, rows)
    ss.check_scores(out, ncm, qwen, ref, THRESHOLD, start=0, end=2)            # outside the range: not looked at
    with pytest.raises(UserError, match=r"ncm doc 2.*p_min"):
        ss.check_scores(out, ncm, qwen, ref, THRESHOLD, start=2, end=3)
    write_jsonl(out, rows[:8])
    with pytest.raises(UserError, match=r"missing.*ncm doc 2"):
        ss.check_scores(out, ncm, qwen, ref, THRESHOLD, start=2, end=3)


def test_check_catches_a_row_scored_against_other_text_or_other_words(tmp_path):
    (ncm, qwen, ref), out = scored_file(tmp_path)
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    rows[2]["article_sha256"] = "f" * 16
    write_jsonl(out, rows)
    with pytest.raises(UserError, match=r"qwen3-1.7b doc 0.*article"):
        ss.check_scores(out, ncm, qwen, ref, THRESHOLD)
    rows[2]["article_sha256"] = article_hash(json.loads(ncm.read_text().splitlines()[0])["article"])
    rows[2]["sentences"][0]["text"] = "something else."
    write_jsonl(out, rows)
    with pytest.raises(UserError, match=r"qwen3-1.7b doc 0.*summary"):
        ss.check_scores(out, ncm, qwen, ref, THRESHOLD)


def test_check_catches_flags_and_minimums_that_do_not_follow_from_the_scores(tmp_path):
    (ncm, qwen, ref), out = scored_file(tmp_path, scorer=fake_scorer(rule=lambda chunk, claim: 0.9)[0])
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    rows[0]["unsupported"] = True
    write_jsonl(out, rows)
    with pytest.raises(UserError, match=r"ncm doc 0.*unsupported"):
        ss.check_scores(out, ncm, qwen, ref, THRESHOLD)
    rows[0]["unsupported"] = False
    rows[0]["p_min"] = 0.5
    write_jsonl(out, rows)
    with pytest.raises(UserError, match=r"ncm doc 0.*p_min"):
        ss.check_scores(out, ncm, qwen, ref, THRESHOLD)


def test_check_names_a_damaged_line_and_a_missing_file(tmp_path):
    (ncm, qwen, ref), out = scored_file(tmp_path)
    out.write_text(out.read_text() + "{broken\n", encoding="utf-8")
    with pytest.raises(UserError, match=r"scores.jsonl line 13"):
        ss.check_scores(out, ncm, qwen, ref, THRESHOLD)
    with pytest.raises(UserError, match="not found"):
        ss.check_scores(tmp_path / "nope.jsonl", ncm, qwen, ref, THRESHOLD)


def test_main_check_runs_the_precondition_and_exits_0_only_for_a_complete_file(tmp_path, capsys):
    files, out = scored_file(tmp_path)
    code, log, _, seen = run_main(tmp_path, ["--check"], files=files)
    assert code == 0 and len(seen) == 1 and any("one row for each of 12" in x for x in log.lines)
    out.write_text("\n".join(out.read_text().splitlines()[:-2]) + "\n", encoding="utf-8")
    code, _, _, _ = run_main(tmp_path, ["--check"], files=files)
    assert code == 1 and "missing" in capsys.readouterr().err


# ---- the committed files, and the script as a program ---------------------------------------

def test_the_committed_validation_and_notes_satisfy_the_precondition():
    line = ss.require_usable_scorer(RESULTS / "scorer_validation.json", ROOT / "docs" / "ncm_faithfulness_notes.md")
    assert line.startswith("Decision 2.3: USABLE")


def test_the_threshold_comes_from_the_validation_file(tmp_path):
    assert ss.read_threshold(make_validation(tmp_path, 0.13)) == 0.13
    assert ss.read_threshold(RESULTS / "scorer_validation.json") == 0.07


def test_a_validation_file_without_a_threshold_is_refused(tmp_path):
    bad = tmp_path / "v.json"
    bad.write_text(json.dumps({"threshold": "high"}), encoding="utf-8")
    with pytest.raises(UserError, match="threshold"):
        ss.read_threshold(bad)
    bad.write_text(json.dumps({}), encoding="utf-8")
    with pytest.raises(UserError, match="threshold"):
        ss.read_threshold(bad)


def test_the_script_run_with_a_missing_validation_file_exits_1_with_one_line(tmp_path):
    ncm, qwen, ref = make_files(tmp_path)
    proc = subprocess.run([sys.executable, str(SCRIPT), "--articles", str(ncm), "--qwen", str(qwen),
                           "--reference", str(ref), "--out", str(tmp_path / "s.jsonl"),
                           "--validation", str(tmp_path / "missing.json")], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 1
    assert proc.stderr.count("\n") == 1 and proc.stderr.startswith("error: validation file not found")
    assert "Traceback" not in proc.stderr and not (tmp_path / "s.jsonl").exists()


def test_the_committed_scores_file_passes_its_own_check():
    threshold = ss.read_threshold(RESULTS / "scorer_validation.json")
    msg = ss.check_scores(RESULTS / "scores.jsonl", RESULTS / "ncm_summaries.jsonl", RESULTS / "qwen_summaries.jsonl",
                          RESULTS / "reference_summaries.jsonl", threshold)
    assert msg == "scores.jsonl holds one row for each of 400 (system, document) pairs: 4 systems, 100 documents, 0 to 99"


def test_every_committed_score_row_has_one_sentence_a_score_in_range_and_an_input_the_model_could_read_whole():
    rows = [json.loads(x) for x in (RESULTS / "scores.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 400
    for r in rows:
        assert r["n_sentences"] == 1 and r["flag"] == "", (r["system"], r["index"])
        assert all(0.0 <= s["p_max"] <= 1.0 and s["max_input_tokens"] <= sf.MAX_LEN for s in r["sentences"])
