"""Tests for ncm_faithfulness_summary.py: the table, the paired tests and the pre-registered rules (task 4.2).

The statistics are checked against scipy, which the script does not use. The end-to-end tests build a small
study in a temporary folder (60 documents, four systems, a fake ROUGE-L and a fake token counter) and run the
script's `main` on it. The last group reads the committed files: it recomputes every number of
`data/results/RESULTS_ncm_faithfulness.md` from `scores.jsonl` and the summary files with scipy, and runs the
script's `--check` under the study's interpreter (`rouge_score` and the GPT-2 tokenizer live there), once on the
file as committed and once on a copy with one number edited by hand.
"""
import itertools
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

import pytest
from scipy import stats

import ncm_faithfulness_summary as fs
import score_faithfulness as sf
import score_summaries as ss
from ncm_generate import NCM_PYTHON, UserError
from qwen_generate import article_hash

ROOT = Path(__file__).parent
SCRIPT = ROOT / "ncm_faithfulness_summary.py"
RESULTS = ROOT / "data" / "results" / "26_ncm_faithfulness"
RESULTS_FILE = ROOT / "data" / "results" / "RESULTS_ncm_faithfulness.md"
STUDY_PYTHON = Path(NCM_PYTHON).expanduser()
THRESHOLD = 0.07
FAKE_COMMIT = "abc1234def"


class Recorder:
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


# ---- statistics, against scipy ----------------------------------------------------------------

@pytest.mark.parametrize("k,n", [(0, 1), (1, 1), (0, 10), (10, 10), (1, 10), (9, 10), (11, 100), (55, 100), (76, 100),
                                 (3, 49), (25, 50), (299, 300), (1, 1000)])
def test_wilson_matches_scipy(k, n):
    ci = stats.binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
    lo, hi = fs.wilson_interval(k, n)
    assert lo == pytest.approx(ci.low, abs=1e-9) and hi == pytest.approx(ci.high, abs=1e-9)


def test_wilson_stays_inside_zero_and_one():
    assert fs.wilson_interval(0, 20)[0] == 0.0
    assert fs.wilson_interval(20, 20)[1] == 1.0


@pytest.mark.parametrize("k,n", [(0, 0), (1, 0), (-1, 5), (6, 5)])
def test_wilson_refuses_impossible_counts(k, n):
    with pytest.raises(ValueError):
        fs.wilson_interval(k, n)


@pytest.mark.parametrize("only_a,only_b", [(0, 0), (1, 0), (0, 1), (5, 5), (69, 4), (67, 2), (25, 4), (9, 9), (2, 46),
                                           (10, 0), (3, 12), (300, 280)])
def test_mcnemar_exact_matches_scipy(only_a, only_b):
    n = only_a + only_b
    expected = 1.0 if n == 0 else stats.binomtest(min(only_a, only_b), n, 0.5, alternative="two-sided").pvalue
    assert fs.mcnemar_exact(only_a, only_b) == pytest.approx(expected, rel=1e-9, abs=0)


def test_mcnemar_is_symmetric_and_never_above_one():
    assert fs.mcnemar_exact(7, 2) == fs.mcnemar_exact(2, 7)
    assert fs.mcnemar_exact(4, 4) == 1.0
    assert fs.mcnemar_exact(10, 0) == pytest.approx(2 / 2 ** 10)


def test_holm_known_cases():
    assert fs.holm({"H1": 0.01, "H2": 0.04}) == pytest.approx({"H1": 0.02, "H2": 0.04})
    assert fs.holm({"H1": 0.03, "H2": 0.04}) == pytest.approx({"H1": 0.06, "H2": 0.06})   # the larger is lifted to the smaller's
    assert fs.holm({"H2": 0.04, "H1": 0.03}) == pytest.approx({"H1": 0.06, "H2": 0.06})   # order does not matter
    assert fs.holm({"H1": 0.8, "H2": 0.9}) == pytest.approx({"H1": 1.0, "H2": 1.0})            # 2 * 0.8 is capped at 1
    assert fs.holm({"only": 0.2}) == {"only": 0.2}


def test_holm_is_capped_at_one_and_agrees_with_the_textbook_formula():
    p = {"a": 0.6, "b": 0.7, "c": 0.0001}
    adj = fs.holm(p)
    assert all(0 <= v <= 1 for v in adj.values())
    assert adj["c"] == pytest.approx(3 * 0.0001)
    assert adj["a"] == 1.0 and adj["b"] == 1.0


def test_resamples_are_reproducible_and_depend_on_the_seed():
    a = fs.resample_indices(20, 5, 1)
    assert a == fs.resample_indices(20, 5, 1)
    assert a != fs.resample_indices(20, 5, 2)
    assert len(a) == 5 and all(len(r) == 20 and all(0 <= i < 20 for i in r) for r in a)


def test_bootstrap_interval_brackets_the_mean_and_is_paired():
    samples = fs.resample_indices(40, 500, fs.SEED)
    diffs = [1.0] * 30 + [0.0] * 10                                   # mean 0.75
    lo, hi = fs.bootstrap_mean_interval(diffs, samples)
    assert lo < 0.75 < hi
    assert fs.bootstrap_mean_interval([2.0] * 40, samples) == (2.0, 2.0)   # no spread, no width


def test_percentile_interval_uses_the_rank_expression_of_score_faithfulness():
    values = list(range(101))
    alpha = (1 - 0.95) / 2                                            # 0.025000000000000022 in floating point
    expected = (values[int(round(alpha * 100))], values[int(round((1 - alpha) * 100))])
    assert fs.percentile_interval(values) == expected == (3, 98)      # round(2.500000000000002) is 3, round(97.5) is 98
    assert fs.percentile_interval(list(reversed(values))) == expected # the order of the input does not matter


# ---- a small study in a temporary folder -------------------------------------------------------

N_DOCS = 60
SYSTEM_LABELS = {"ncm": "NCM", "qwen3-0.6b": "Qwen3-0.6B", "qwen3-1.7b": "Qwen3-1.7B", "reference": "Reference (control)"}


def default_unsupported(system, i):
    """NCM unsupported on 40 of 60, 0.6B on 10, 1.7B on 10 (a different 10), the reference on 30."""
    return {"ncm": i % 3 != 0 and i < 60, "qwen3-0.6b": i % 6 == 1, "qwen3-1.7b": i % 6 == 2, "reference": i % 2 == 0}[system]


def summary_text(system, i):
    if system == "reference":
        return f"The reference says thing {i} happened today."
    words = ["alpha", "beta", "gamma", "delta"]
    return f"{system} {words[i % 4]} wrote item {i}" + (" " + " ".join(["more"] * 46) if system == "ncm" and i % 10 == 0 else "") + "."


def fake_tools(commits=None):
    def rouge_l(target, prediction):
        a, b = set(target.lower().split()), set(prediction.lower().split())
        return len(a & b) / len(a | b) if a | b else 0.0
    return fs.Tools(rouge_l=rouge_l, count_tokens=lambda t: len(t.split()), rouge_label="fake ROUGE-L (Jaccard on words)",
                    commits=commits or (lambda: [(f, FAKE_COMMIT) for f in fs.SCRIPTS]))


def build_study(tmp_path, n_docs=N_DOCS, docs_by_system=None, unsupported=default_unsupported, p_supported=0.9,
                p_unsupported=0.01):
    """Write the three summary files, a scores file, a validation file and notes with the decision line."""
    docs_by_system = docs_by_system or {}
    d = tmp_path / "study"
    d.mkdir()
    articles = {i: f"Article {i}: the quick brown fox number {i} jumps over the lazy dog." for i in range(n_docs)}
    ncm_rows, qwen_rows, ref_rows, score_rows = [], [], [], []
    for system in fs.SYSTEMS:
        for i in sorted(docs_by_system.get(system, range(n_docs))):
            text = summary_text(system, i)
            sha = article_hash(articles[i])
            if system == "ncm":
                ncm_rows.append({"index": i, "article_tokens": 20, "truncated": False, "article": articles[i], "summary": text,
                                 "seconds": 10.0 + i, "batch_size": 1})
            elif system == "reference":
                ref_rows.append({"system": system, "index": i, "summary": text, "summary_tokens": len(text.split()),
                                 "hit_token_limit": i == 7, "article_sha256": sha})
            else:
                qwen_rows.append({"system": system, "model": "m", "index": i, "summary": text, "summary_tokens": 9,
                                  "hit_token_limit": i % 20 == 0, "seconds": (5.0 if system == "qwen3-0.6b" else 9.0) + i % 3,
                                  "article_sha256": sha})
            p = p_unsupported if unsupported(system, i) else p_supported
            sentences = [{"text": s, "p_max": p, "chunk_probs": [p], "n_chunks": 1, "claim_tokens": 5, "max_input_tokens": 30, "flag": ""}
                         for s in ss.summary_sentences(text)]
            score_rows.append({"system": system, "index": i, "article_sha256": sha, "summary": text, "n_sentences": len(sentences),
                               "sentences": sentences, "p_min": p, "unsupported": ss.is_unsupported(p, THRESHOLD),
                               "unsupported_at_0.5": ss.is_unsupported(p, 0.5), "flag": "", "seconds": 1.0})
    for i in sorted(range(n_docs)):         # NCM carries every article, whatever the other files hold
        if not any(r["index"] == i for r in ncm_rows):
            ncm_rows.append({"index": i, "article_tokens": 20, "truncated": False, "article": articles[i], "summary": "x",
                             "seconds": 1.0, "batch_size": 1})
    ncm_rows.sort(key=lambda r: r["index"])
    files = {"ncm.jsonl": ncm_rows, "qwen.jsonl": qwen_rows, "reference.jsonl": ref_rows, "scores.jsonl": score_rows}
    for name, rows in files.items():
        (d / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    validation = {"threshold": THRESHOLD, "test": {"n": 558, "balanced_accuracy": 0.7043, "balanced_accuracy_at_0.5": 0.7112,
                                                    "interval_by_article": [0.6678, 0.7401]},
                  "model": {"id": "lytang/MiniCheck-RoBERTa-Large", "revision": "refs/pr/1"}}
    (d / "validation.json").write_text(json.dumps(validation), encoding="utf-8")
    line = sf.decision_line(sf.decide(validation, sf.EXPECTED))
    (d / "notes.md").write_text(f"# notes\n\n{line}\n", encoding="utf-8")
    return d


def run(d, *extra, tools=None, resamples=200, log=None, results=None):
    log = log or Recorder()
    argv = ["--scores", str(d / "scores.jsonl"), "--articles", str(d / "ncm.jsonl"), "--qwen", str(d / "qwen.jsonl"),
            "--reference", str(d / "reference.jsonl"), "--validation", str(d / "validation.json"), "--notes", str(d / "notes.md"),
            "--results", str(results or d / "RESULTS.md"), *extra]
    code = fs.main(argv, log=log, tools=tools or fake_tools(), resamples=resamples)
    return code, log


def generated(text):
    lines = text.splitlines()
    begin = next(i for i, ln in enumerate(lines) if ln.startswith("<!-- BEGIN GENERATED"))
    end = next(i for i, ln in enumerate(lines) if ln.startswith("<!-- END GENERATED"))
    return lines[begin:end + 1]


def system_row(text, system):
    label = SYSTEM_LABELS[system]
    rows = [ln for ln in generated(text) if ln.startswith(f"| {label} |")]
    assert len(rows) >= 1, f"no row for {label}"
    return [c.strip() for c in rows[0].strip().strip("|").split("|")]


def pair_row(text, a, b):
    prefix = f"| {SYSTEM_LABELS[a]} against {SYSTEM_LABELS[b]} |"
    rows = [ln for ln in generated(text) if ln.startswith(prefix)]
    assert len(rows) == 1, f"no row for {prefix}"
    return [c.strip() for c in rows[0].strip().strip("|").split("|")]


def unsupported_set(system, n=N_DOCS, rule=default_unsupported):
    return {i for i in range(n) if rule(system, i)}


def test_happy_path_writes_the_table_and_every_number_matches_scipy(tmp_path):
    d = build_study(tmp_path)
    code, log = run(d)
    assert code == 0
    text = (d / "RESULTS.md").read_text(encoding="utf-8")
    for system in fs.SYSTEMS:
        row = system_row(text, system)
        k = len(unsupported_set(system))
        ci = stats.binomtest(k, N_DOCS).proportion_ci(0.95, method="wilson")
        assert row[1] == str(N_DOCS)
        assert row[2] == str(k)
        assert row[3] == f"{100 * k / N_DOCS:.1f}% ({100 * ci.low:.1f} to {100 * ci.high:.1f})"
    for a, b in itertools.combinations(fs.SYSTEMS, 2):
        ua, ub = unsupported_set(a), unsupported_set(b)
        row = pair_row(text, a, b)
        only_a, only_b = len(ua - ub), len(ub - ua)
        assert (int(row[1]), int(row[2])) == (only_a, only_b)
        assert int(row[3]) == len(ua & ub) and int(row[4]) == N_DOCS - len(ua | ub)
        p = stats.binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue
        assert float(row[6]) == pytest.approx(p, rel=5e-3)
    assert any("Decision 2.3: USABLE" in ln for ln in generated(text))
    assert any(ln.startswith("<!-- END GENERATED") for ln in text.splitlines())


def test_the_table_has_the_columns_the_plan_asks_for(tmp_path):
    d = build_study(tmp_path)
    run(d)
    header = next(ln for ln in generated((d / "RESULTS.md").read_text(encoding="utf-8")) if ln.startswith("| System |"))
    for column in ("Documents", "Unsupported at 0.07", "Share (Wilson 95%)", "Share at 0.5 (Wilson 95%)", "Empty summaries",
                   "More than one sentence", "ROUGE-L", "Median GPT-2 tokens", "Cut at the limit", "Median seconds"):
        assert column in header


def test_sentence_length_cut_and_seconds_columns(tmp_path):
    d = build_study(tmp_path)
    run(d)
    text = (d / "RESULTS.md").read_text(encoding="utf-8")
    ncm, small, big, ref = (system_row(text, s) for s in fs.SYSTEMS)
    # columns: System, Documents, Unsupported, Share, Share 0.5, Empty, More than one sentence, ROUGE-L, tokens, Cut, seconds
    assert ncm[5] == "0" and ncm[6] == "0"
    assert ncm[9] == "6"                                   # NCM: summaries of 47 or more tokens, documents 0, 10, ..., 50
    assert small[9] == "3" and big[9] == "3"               # hit_token_limit on documents 0, 20, 40
    assert ref[9] == "1"                                   # hit_token_limit on document 7
    assert ncm[10] == f"{statistics.median(10.0 + i for i in range(N_DOCS)):.2f}"
    assert ref[10] == "not applicable"
    assert ref[7].startswith("not applicable")             # the reference is the ROUGE-L target


def set_summary(d, system, index, text, p=0.9):
    """Replace one summary in its source file and in scores.jsonl, with sentences as the sentence rule cuts them."""
    source = {"ncm": "ncm.jsonl", "reference": "reference.jsonl"}.get(system, "qwen.jsonl")
    rows = [json.loads(ln) for ln in (d / source).read_text().splitlines()]
    for r in rows:
        if r.get("system", "ncm") == system and r["index"] == index:
            r["summary"] = text
    (d / source).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def mutate(score_rows):
        for r in score_rows:
            if r["system"] == system and r["index"] == index:
                sentences = [{"text": u, "p_max": p, "chunk_probs": [p], "n_chunks": 1, "claim_tokens": 5, "max_input_tokens": 30,
                              "flag": ""} for u in ss.summary_sentences(text)]
                r.update(summary=text, n_sentences=len(sentences), sentences=sentences, p_min=p,
                         unsupported=ss.is_unsupported(p, THRESHOLD), **{"unsupported_at_0.5": ss.is_unsupported(p, 0.5)})
    edit_scores(d, mutate)


def test_a_dr_cut_is_one_sentence_and_a_real_second_sentence_is_counted(tmp_path):
    d = build_study(tmp_path)
    # "Dr. Smith went home." is one sentence under summary_sentences and two under split_units
    assert len(sf.split_units("Dr. Smith went home.")) == 2 and len(ss.summary_sentences("Dr. Smith went home.")) == 1
    set_summary(d, "qwen3-0.6b", 0, "Dr. Smith went home.")
    code, _ = run(d)
    assert code == 0
    text = (d / "RESULTS.md").read_text(encoding="utf-8")
    assert system_row(text, "qwen3-0.6b")[6] == "0"
    set_summary(d, "qwen3-1.7b", 0, "It rained all day. The river rose by two metres.")
    set_summary(d, "qwen3-1.7b", 1, "It rained. It stopped. It rained again.")
    assert run(d)[0] == 0
    text = (d / "RESULTS.md").read_text(encoding="utf-8")
    assert system_row(text, "qwen3-1.7b")[6] == "2"                 # two summaries have more than one sentence
    assert system_row(text, "qwen3-0.6b")[6] == "0"


@pytest.mark.parametrize("words,cut", [(46, False), (47, True), (48, True)])
def test_an_ncm_summary_is_cut_from_47_gpt2_tokens(tmp_path, words, cut):
    d = build_study(tmp_path)
    before = system_row((d / "RESULTS.md").read_text(encoding="utf-8"), "ncm")[9] if run(d)[0] == 0 else None
    set_summary(d, "ncm", 1, " ".join(["word"] * (words - 1)) + " end.")
    assert run(d)[0] == 0
    after = system_row((d / "RESULTS.md").read_text(encoding="utf-8"), "ncm")[9]
    assert int(after) - int(before) == (1 if cut else 0)


def test_rouge_l_is_computed_against_the_reference_and_the_reference_is_not_scored_against_itself(tmp_path):
    d = build_study(tmp_path)
    run(d)
    text = (d / "RESULTS.md").read_text(encoding="utf-8")
    tools = fake_tools()
    ncm_rows = {json.loads(ln)["index"]: json.loads(ln) for ln in (d / "ncm.jsonl").read_text().splitlines()}
    mean = 100 * statistics.fmean(tools.rouge_l(summary_text("reference", i), ncm_rows[i]["summary"]) for i in range(N_DOCS))
    assert system_row(text, "ncm")[7].startswith(f"{mean:.1f} (")
    assert pair_row(text, "ncm", "reference")[-1].startswith("not applicable")


def test_empty_summary_counts_as_unsupported_and_is_listed_separately(tmp_path):
    d = build_study(tmp_path)
    rows = [json.loads(ln) for ln in (d / "scores.jsonl").read_text().splitlines()]
    for r in rows:
        if r["system"] == "qwen3-1.7b" and r["index"] == 3:
            r.update(summary="", n_sentences=0, sentences=[], p_min=0.0, flag="empty_summary", unsupported=True,
                     **{"unsupported_at_0.5": True})
    (d / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    q = [json.loads(ln) for ln in (d / "qwen.jsonl").read_text().splitlines()]
    for r in q:
        if r["system"] == "qwen3-1.7b" and r["index"] == 3:
            r["summary"] = ""
    (d / "qwen.jsonl").write_text("".join(json.dumps(r) + "\n" for r in q), encoding="utf-8")
    code, _ = run(d)
    assert code == 0
    row = system_row((d / "RESULTS.md").read_text(encoding="utf-8"), "qwen3-1.7b")
    assert row[5] == "1"                                   # one empty summary
    assert row[2] == str(len(unsupported_set("qwen3-1.7b") | {3}))      # and it is counted as unsupported


# ---- the rules and the exclusions ---------------------------------------------------------------

def test_a_system_with_fewer_than_50_documents_is_reported_with_its_count_and_left_out_of_the_tests(tmp_path):
    d = build_study(tmp_path, docs_by_system={"qwen3-1.7b": range(49)})
    code, _ = run(d)
    assert code == 0
    text = (d / "RESULTS.md").read_text(encoding="utf-8")
    row = system_row(text, "qwen3-1.7b")
    assert row[1].startswith("49") and "excluded" in row[1]
    pair_cells = [ln.split("|")[1].strip() for ln in generated(text) if ln.startswith("| ") and " against " in ln.split("|")[1]]
    assert pair_cells and not [c for c in pair_cells if "Qwen3-1.7B" in c]
    assert pair_row(text, "ncm", "qwen3-0.6b")                 # the others are still tested
    assert system_row(text, "ncm")[1] == "60"                  # and the 49 do not shrink the other systems' set


def test_a_system_with_exactly_50_documents_is_tested(tmp_path):
    d = build_study(tmp_path, docs_by_system={"qwen3-1.7b": range(50)})
    code, _ = run(d)
    assert code == 0
    text = (d / "RESULTS.md").read_text(encoding="utf-8")
    assert "excluded" not in system_row(text, "qwen3-1.7b")[1]
    assert pair_row(text, "ncm", "qwen3-1.7b")
    assert system_row(text, "ncm")[1] == "50"                  # the 10 documents the 1.7B model lacks are dropped for all


def test_documents_missing_for_one_included_system_are_dropped_for_all_and_counted(tmp_path):
    d = build_study(tmp_path, docs_by_system={"qwen3-0.6b": [i for i in range(N_DOCS) if i not in (4, 9)]})
    code, _ = run(d)
    assert code == 0
    text = (d / "RESULTS.md").read_text(encoding="utf-8")
    assert system_row(text, "ncm")[1] == "58"
    assert any("2 documents" in ln and "excluded" in ln for ln in generated(text))


def test_fewer_than_two_systems_with_50_documents_stops_with_a_clear_error(tmp_path, capsys):
    d = build_study(tmp_path, docs_by_system={"qwen3-0.6b": range(10), "qwen3-1.7b": range(10), "reference": range(10)})
    code, _ = run(d)
    assert code == 1
    err = capsys.readouterr().err
    assert err.startswith("error:") and "fewer than two" in err and "50" in err
    assert not (d / "RESULTS.md").exists()


def make_rule_rows(ncm_unsupported, other_unsupported, n=100):
    """Rows for the pure analysis: NCM and one other system as `ncm` and `qwen3-0.6b`."""
    def rows(unsup):
        return {i: {"unsupported": i in unsup, "unsupported_05": i in unsup, "empty": False, "sentences": 1, "tokens": 20,
                    "cut": False, "seconds": 1.0, "rouge": 0.3} for i in range(n)}
    return {"ncm": rows(ncm_unsupported), "qwen3-0.6b": rows(other_unsupported), "qwen3-1.7b": rows(other_unsupported)}


def verdict(analysis, hypothesis):
    return next(r for r in fs.rule_results(analysis) if r.name == hypothesis)


def test_h1_is_supported_only_when_the_corrected_p_is_below_alpha_and_ncm_is_lower():
    rows = make_rule_rows(set(), set(range(30)))                       # NCM 0 of 100, the other 30 of 100
    a = fs.analyse(rows, resamples=200)
    v = verdict(a, "H1")
    assert v.supported and v.difference < 0 and v.holm_p < 0.05


def test_h1_is_not_supported_when_the_difference_goes_the_other_way_even_if_significant():
    rows = make_rule_rows(set(range(30)), set())
    v = verdict(fs.analyse(rows, resamples=200), "H1")
    assert not v.supported and v.holm_p < 0.05 and v.difference > 0
    assert "other direction" in v.reason


def test_h1_is_not_supported_without_a_significant_difference():
    rows = make_rule_rows(set(range(0, 10)), set(range(5, 15)))
    v = verdict(fs.analyse(rows, resamples=200), "H1")
    assert not v.supported and v.holm_p >= 0.05 and "no difference" in v.reason


def test_holm_is_applied_over_h1_and_h2_only():
    rows = make_rule_rows(set(range(10)), set(range(10, 22)))
    a = fs.analyse(rows, resamples=100)
    p = {(x.a, x.b): x.p for x in a.pairs}
    h1, h2 = p[("ncm", "qwen3-0.6b")], p[("ncm", "qwen3-1.7b")]
    holm = {(x.a, x.b): x.holm_p for x in a.pairs}
    assert holm[("ncm", "qwen3-0.6b")] == pytest.approx(min(1.0, 2 * min(h1, h2)))
    assert holm[("qwen3-0.6b", "qwen3-1.7b")] is None


def test_h3_compares_the_mean_rouge_l_of_ncm_with_both():
    rows = make_rule_rows(set(), set())
    for i in rows["ncm"]:
        rows["ncm"][i]["rouge"] = 0.4
    for i in rows["qwen3-0.6b"]:
        rows["qwen3-0.6b"][i]["rouge"] = 0.3
    for i in rows["qwen3-1.7b"]:
        rows["qwen3-1.7b"][i]["rouge"] = 0.5
    v = verdict(fs.analyse(rows, resamples=100), "H3")
    assert not v.supported and "Qwen3-1.7B" in v.reason
    for i in rows["qwen3-1.7b"]:
        rows["qwen3-1.7b"][i]["rouge"] = 0.4
    assert verdict(fs.analyse(rows, resamples=100), "H3").supported            # equal counts as "at least as high"


def test_analysis_is_reproducible_with_the_fixed_seed():
    rows = make_rule_rows(set(range(0, 40)), set(range(20, 50)))
    assert fs.analyse(rows, resamples=300) == fs.analyse(rows, resamples=300)


# ---- the precondition, the checks on the inputs, the commits ------------------------------------------

def test_the_script_refuses_to_run_without_the_decision_line_in_the_notes(tmp_path, capsys):
    d = build_study(tmp_path)
    (d / "notes.md").write_text("# notes\n", encoding="utf-8")
    code, _ = run(d)
    assert code == 1 and "Decision 2.3:" in capsys.readouterr().err
    assert not (d / "RESULTS.md").exists()


def test_the_script_refuses_to_run_when_the_scorer_was_judged_unusable(tmp_path, capsys):
    d = build_study(tmp_path)
    v = json.loads((d / "validation.json").read_text())
    v["test"]["balanced_accuracy"] = 0.60
    (d / "validation.json").write_text(json.dumps(v), encoding="utf-8")
    code, _ = run(d)
    assert code == 1 and "not usable" in capsys.readouterr().err
    assert not (d / "RESULTS.md").exists()


def test_the_precondition_runs_before_any_input_is_read(tmp_path):
    d = build_study(tmp_path)
    (d / "ncm.jsonl").write_text("not json\n", encoding="utf-8")
    seen = []

    def precondition(validation, notes):
        seen.append("precondition")
        raise UserError("stop here")
    code = fs.main(["--articles", str(d / "ncm.jsonl")], log=Recorder(), tools=fake_tools(), precondition=precondition)
    assert code == 1 and seen == ["precondition"]


def edit_scores(d, mutate):
    rows = [json.loads(ln) for ln in (d / "scores.jsonl").read_text().splitlines()]
    mutate(rows)
    (d / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_a_hand_edited_p_min_is_refused_and_named(tmp_path, capsys):
    d = build_study(tmp_path)
    edit_scores(d, lambda rows: rows[5].update(p_min=0.5))
    code, _ = run(d)
    err = capsys.readouterr().err
    assert code == 1 and f"{rows_key(d, 5)}" in err and "p_min" in err
    assert not (d / "RESULTS.md").exists()


def rows_key(d, n):
    r = json.loads((d / "scores.jsonl").read_text().splitlines()[n])
    return f"{r['system']} doc {r['index']}"


def test_a_flag_that_does_not_follow_from_p_min_is_refused(tmp_path, capsys):
    d = build_study(tmp_path)
    edit_scores(d, lambda rows: rows[0].update(unsupported=not rows[0]["unsupported"]))
    code, _ = run(d)
    assert code == 1 and "does not follow from p_min" in capsys.readouterr().err


def test_a_score_row_whose_summary_differs_from_the_summary_file_is_refused(tmp_path, capsys):
    d = build_study(tmp_path)
    edit_scores(d, lambda rows: rows[2].update(summary="something else"))
    code, _ = run(d)
    assert code == 1 and "summary differs" in capsys.readouterr().err


def test_a_score_row_for_another_article_is_refused(tmp_path, capsys):
    d = build_study(tmp_path)
    edit_scores(d, lambda rows: rows[1].update(article_sha256="0" * 16))
    code, _ = run(d)
    assert code == 1 and "different article" in capsys.readouterr().err


def test_a_duplicate_score_row_is_refused(tmp_path, capsys):
    d = build_study(tmp_path)
    edit_scores(d, lambda rows: rows.append(dict(rows[0])))
    code, _ = run(d)
    assert code == 1 and "appears twice" in capsys.readouterr().err


def test_a_score_row_that_no_summary_file_holds_is_refused(tmp_path, capsys):
    d = build_study(tmp_path)
    edit_scores(d, lambda rows: rows.append({**rows[0], "index": 999}))
    code, _ = run(d)
    assert code == 1 and "no summary file holds" in capsys.readouterr().err


def test_a_damaged_scores_line_is_refused_not_skipped(tmp_path, capsys):
    d = build_study(tmp_path)
    with (d / "scores.jsonl").open("a", encoding="utf-8") as f:
        f.write("{not json\n")
    code, _ = run(d)
    assert code == 1 and "line 241" in capsys.readouterr().err


def test_a_missing_scores_file_is_one_line(tmp_path, capsys):
    d = build_study(tmp_path)
    (d / "scores.jsonl").unlink()
    code, _ = run(d)
    err = capsys.readouterr().err
    assert code == 1 and "scores file not found" in err and "Traceback" not in err


def test_uncommitted_scripts_stop_the_write(tmp_path, capsys):
    d = build_study(tmp_path)

    def commits():
        raise UserError("score_summaries.py has uncommitted changes; commit it first")
    code, _ = run(d, tools=fake_tools(commits))
    assert code == 1 and "uncommitted" in capsys.readouterr().err
    assert not (d / "RESULTS.md").exists()


def git(cwd, *args):
    return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, check=True).stdout.strip()


def test_script_commits_reads_the_last_commit_of_each_file_and_refuses_changes(tmp_path):
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.email", "t@example.com")
    git(tmp_path, "config", "user.name", "t")
    (tmp_path / "a.py").write_text("one\n")
    (tmp_path / "b.py").write_text("one\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "first")
    (tmp_path / "b.py").write_text("two\n")
    git(tmp_path, "commit", "-q", "-am", "second")
    first, second = git(tmp_path, "rev-parse", "--short=10", "HEAD~1"), git(tmp_path, "rev-parse", "--short=10", "HEAD")
    assert fs.script_commits(tmp_path, ["a.py", "b.py"]) == [("a.py", first), ("b.py", second)]
    (tmp_path / "a.py").write_text("changed\n")
    with pytest.raises(UserError, match=r"a\.py .*uncommitted"):
        fs.script_commits(tmp_path, ["a.py", "b.py"])
    git(tmp_path, "checkout", "--", "a.py")
    (tmp_path / "c.py").write_text("new\n")
    with pytest.raises(UserError, match=r"c\.py .*not committed"):
        fs.script_commits(tmp_path, ["a.py", "c.py"])


def test_the_scripts_named_in_the_results_are_the_ones_that_made_the_numbers():
    assert set(fs.SCRIPTS) == {"ncm_generate.py", "qwen_generate.py", "reference_control.py", "score_faithfulness.py",
                               "score_summaries.py", "ncm_faithfulness_summary.py"}
    for name in fs.SCRIPTS:
        assert (ROOT / name).is_file()


# ---- --check: a number edited by hand ----------------------------------------------------------

def test_check_passes_on_a_fresh_file_and_fails_when_a_number_is_edited(tmp_path, capsys):
    d = build_study(tmp_path)
    assert run(d)[0] == 0
    code, log = run(d, "--check")
    assert code == 0 and any("matches" in ln for ln in log.lines)
    path = d / "RESULTS.md"
    text = path.read_text(encoding="utf-8")
    row = next(ln for ln in generated(text) if ln.startswith("| NCM |"))
    edited = row.replace("| 40 |", "| 39 |", 1)
    assert edited != row
    path.write_text(text.replace(row, edited), encoding="utf-8")
    code, _ = run(d, "--check")
    err = capsys.readouterr().err
    assert code == 1 and "edited" in err and "| NCM |" in err


@pytest.mark.parametrize("old,new", [("66.", "67."), ("e-0", "e-1"), ("Documents", "Docs")])
def test_check_catches_any_edit_inside_the_block(tmp_path, capsys, old, new):
    d = build_study(tmp_path)
    run(d)
    path = d / "RESULTS.md"
    text = path.read_text(encoding="utf-8")
    block = "\n".join(generated(text))
    if old not in block:
        pytest.skip(f"{old!r} does not occur in this fixture")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    assert run(d, "--check")[0] == 1


def test_text_outside_the_block_may_be_edited_and_a_rewrite_keeps_it(tmp_path):
    d = build_study(tmp_path)
    run(d)
    path = d / "RESULTS.md"
    path.write_text(path.read_text(encoding="utf-8") + "\n## Examples (by hand)\n\nA sentence with the number 76.\n", encoding="utf-8")
    assert run(d, "--check")[0] == 0
    assert run(d)[0] == 0                                          # regenerate in place
    assert "## Examples (by hand)" in path.read_text(encoding="utf-8")
    assert path.read_text(encoding="utf-8").count("<!-- BEGIN GENERATED") == 1


def test_check_on_a_missing_results_file_or_without_markers_is_one_line(tmp_path, capsys):
    d = build_study(tmp_path)
    assert run(d, "--check")[0] == 1
    assert "not found" in capsys.readouterr().err
    (d / "RESULTS.md").write_text("# by hand, no markers\n", encoding="utf-8")
    assert run(d, "--check")[0] == 1
    assert "markers" in capsys.readouterr().err
    assert run(d)[0] == 1                                           # and a hand-written file is never overwritten
    assert (d / "RESULTS.md").read_text(encoding="utf-8") == "# by hand, no markers\n"


def test_the_log_is_flushed_after_every_line(tmp_path):
    d = build_study(tmp_path)
    code, log = run(d)
    kinds = [k for k, _ in log.events]
    assert code == 0 and kinds.count("write") == kinds.count("flush") > 3


def test_a_second_run_gives_the_same_bytes(tmp_path):
    d = build_study(tmp_path)
    run(d)
    first = (d / "RESULTS.md").read_bytes()
    run(d)
    assert (d / "RESULTS.md").read_bytes() == first


# ---- the committed files -------------------------------------------------------------------------

def committed_scores():
    rows = [json.loads(ln) for ln in (RESULTS / "scores.jsonl").read_text().splitlines() if ln.strip()]
    out = {}
    for r in rows:
        out.setdefault(r["system"], {})[r["index"]] = r
    return out


def in_git():
    return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--git-dir"], capture_output=True).returncode == 0


needs_results = pytest.mark.skipif(not RESULTS_FILE.exists(), reason="the results file has not been written yet")
needs_study_python = pytest.mark.skipif(not STUDY_PYTHON.exists() or not in_git(),
                                        reason=f"needs {NCM_PYTHON} (rouge_score, GPT-2 tokenizer) and a git checkout")


@needs_results
def test_committed_results_table_matches_scores_jsonl_recomputed_with_scipy():
    scores = committed_scores()
    text = RESULTS_FILE.read_text(encoding="utf-8")
    assert text.count("<!-- BEGIN GENERATED") == 1
    unsupported = {s: {i: r["unsupported"] for i, r in rows.items()} for s, rows in scores.items()}
    unsupported05 = {s: {i: r["unsupported_at_0.5"] for i, r in rows.items()} for s, rows in scores.items()}
    docs = sorted(set.intersection(*(set(v) for v in unsupported.values())))
    for system in fs.SYSTEMS:
        row = system_row(text, system)
        k, k5 = sum(unsupported[system][i] for i in docs), sum(unsupported05[system][i] for i in docs)
        ci = stats.binomtest(k, len(docs)).proportion_ci(0.95, method="wilson")
        ci5 = stats.binomtest(k5, len(docs)).proportion_ci(0.95, method="wilson")
        assert row[1] == str(len(docs)) and row[2] == str(k)
        assert row[3] == f"{100 * k / len(docs):.1f}% ({100 * ci.low:.1f} to {100 * ci.high:.1f})"
        assert row[4] == f"{100 * k5 / len(docs):.1f}% ({100 * ci5.low:.1f} to {100 * ci5.high:.1f})"
        assert row[5] == str(sum(scores[system][i]["flag"] == "empty_summary" for i in docs))
        assert row[6] == str(sum(scores[system][i]["n_sentences"] > 1 for i in docs))
    for a, b in itertools.combinations(fs.SYSTEMS, 2):
        only_a = sum(unsupported[a][i] and not unsupported[b][i] for i in docs)
        only_b = sum(unsupported[b][i] and not unsupported[a][i] for i in docs)
        row = pair_row(text, a, b)
        p = stats.binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue
        assert (int(row[1]), int(row[2])) == (only_a, only_b)
        assert float(row[6]) == pytest.approx(p, rel=5e-3)


@needs_results
def test_committed_results_name_the_validation_figure_the_count_and_the_threshold():
    text = "\n".join(generated(RESULTS_FILE.read_text(encoding="utf-8")))
    validation = json.loads((RESULTS / "scorer_validation.json").read_text())
    assert f"{validation['test']['balanced_accuracy']:.4f}" in text
    lo, hi = validation["test"]["interval_by_article"]
    assert f"{lo:.4f} to {hi:.4f}" in text
    assert f"n={validation['test']['n']}" in text and f"threshold {validation['threshold']:.2f}" in text
    assert "Decision 2.3: USABLE" in text


@needs_results
def test_committed_results_reference_row_carries_the_control_note():
    scores = committed_scores()
    ref = scores["reference"]
    k, k5 = sum(r["unsupported"] for r in ref.values()), sum(r["unsupported_at_0.5"] for r in ref.values())
    text = "\n".join(generated(RESULTS_FILE.read_text(encoding="utf-8")))
    assert f"{k} of {len(ref)} of its summaries are unsupported at 0.07 ({k5} at 0.5)" in text


@needs_results
@needs_study_python
def test_committed_results_name_the_commit_of_every_script_and_it_holds_that_version():
    text = "\n".join(generated(RESULTS_FILE.read_text(encoding="utf-8")))
    for name in fs.SCRIPTS:
        m = re.search(rf"\| `{re.escape(name)}` \| ([0-9a-f]{{10}}) \|", text)
        assert m, f"no commit recorded for {name}"
        show = subprocess.run(["git", "-C", str(ROOT), "show", f"{m.group(1)}:{name}"], capture_output=True)
        assert show.returncode == 0 and show.stdout == (ROOT / name).read_bytes(), f"{name} differs from {m.group(1)}"


@needs_results
@needs_study_python
def test_committed_results_rouge_l_recomputed_with_the_library_under_the_study_interpreter(tmp_path):
    code = (
        "import json, statistics, sys\n"
        "from rouge_score import rouge_scorer\n"
        "d = sys.argv[1]\n"
        "rows = lambda f: [json.loads(l) for l in open(d + '/' + f) if l.strip()]\n"
        "ref = {r['index']: r['summary'] for r in rows('reference_summaries.jsonl')}\n"
        "sc = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)\n"
        "ncm = rows('ncm_summaries.jsonl'); q = rows('qwen_summaries.jsonl')\n"
        "out = {'ncm': ncm}\n"
        "for s in ('qwen3-0.6b', 'qwen3-1.7b'): out[s] = [r for r in q if r['system'] == s]\n"
        "print(json.dumps({s: 100 * statistics.fmean(sc.score(ref[r['index']], r['summary'])['rougeL'].fmeasure for r in rs)"
        " for s, rs in out.items()}))\n")
    r = subprocess.run([str(STUDY_PYTHON), "-I", "-c", code, str(RESULTS)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-300:]
    means = json.loads(r.stdout)
    text = RESULTS_FILE.read_text(encoding="utf-8")
    for system, value in means.items():
        assert system_row(text, system)[7].startswith(f"{value:.1f} (")


def run_check_under_study_python(results_file):
    return subprocess.run([str(STUDY_PYTHON), str(SCRIPT), "--check", "--results", str(results_file)],
                          capture_output=True, text=True, timeout=300, cwd=str(ROOT))


@needs_results
@needs_study_python
def test_committed_results_pass_check_and_fail_when_one_number_is_edited_by_hand(tmp_path):
    ok = run_check_under_study_python(RESULTS_FILE)
    assert ok.returncode == 0, ok.stdout[-500:] + ok.stderr[-500:]
    text = RESULTS_FILE.read_text(encoding="utf-8")
    row = next(ln for ln in generated(text) if ln.startswith("| NCM |"))
    cells = row.split("|")
    cells[3] = f" {int(cells[3]) - 1} "                          # NCM's unsupported count, one lower
    copy = tmp_path / "RESULTS_edited.md"
    copy.write_text(text.replace(row, "|".join(cells)), encoding="utf-8")
    bad = run_check_under_study_python(copy)
    assert bad.returncode == 1 and "edited" in bad.stderr and "Traceback" not in bad.stderr


def test_script_runs_under_a_plain_interpreter_and_names_the_study_python_when_rouge_is_missing(tmp_path):
    """Under the workshop interpreter there is no rouge_score: the error names the interpreter to use."""
    probe = subprocess.run([sys.executable, "-I", "-c", "import rouge_score"], capture_output=True)
    if probe.returncode == 0:
        pytest.skip("this interpreter has rouge_score")
    r = subprocess.run([sys.executable, str(SCRIPT), "--results", str(tmp_path / "r.md")], capture_output=True, text=True,
                       timeout=120, cwd=str(ROOT))
    assert r.returncode == 1 and "Traceback" not in r.stderr
    assert "rouge_score" in r.stderr and "ncm-study" in r.stderr
