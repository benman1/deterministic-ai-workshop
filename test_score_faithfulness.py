"""Tests for score_faithfulness.py: the MiniCheck scorer, validated on the AggreFact-XSum human labels.

The model needs torch and a 1.4 GB download, so these tests use a fake scorer with the same interface:
one word is one token. Loading the real model is checked by running the script (see
docs/ncm_faithfulness_notes.md, section 2.2). One test uses the real RoBERTa tokenizer when it is already
in the local Hugging Face cache, and is skipped otherwise.
"""
import csv
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

import score_faithfulness as sf

ROOT = Path(__file__).parent
SCRIPT = ROOT / "score_faithfulness.py"
MAX_LEN = 512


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


def words(n, prefix="w", per_sentence=10):
    """n one-word tokens as sentences of `per_sentence` words each: 'w0 w1 ... w9. w10 ...'."""
    out = []
    for i in range(n):
        end = "." if (i + 1) % per_sentence == 0 or i == n - 1 else ""
        out.append(f"{prefix}{i}{end}")
    return " ".join(out)


class FakeScorer:
    """Scorer whose tokenizer is str.split and whose model is a function of the text it was given.

    It records every (chunk, claim) it was asked about, and the token length the model would read.
    `rule(chunk, claim)` returns p(supported).
    """

    def __init__(self, rule=None, max_len=MAX_LEN, overhead=3):
        self.rule = rule or (lambda chunk, claim: 0.9 if claim in chunk else 0.1)
        self.max_len = max_len
        self.overhead = overhead
        self.calls = []

    def count_tokens(self, text):
        return len(text.split())

    def pair_length(self, chunk, claim):
        return self.count_tokens(chunk) + self.count_tokens(claim) + self.overhead

    def prob_supported(self, chunk, claim):
        n = self.pair_length(chunk, claim)
        assert n <= self.max_len, f"the model would cut this input ({n} > {self.max_len})"
        self.calls.append((chunk, claim, n))
        return self.rule(chunk, claim)

    def as_scorer(self):
        return sf.Scorer(self.count_tokens, self.pair_length, self.prob_supported, self.max_len, "fake")


# ---- sentence units and chunks -----------------------------------------------------------------

def test_split_units_keeps_paragraph_breaks_and_sentence_order():
    units = sf.split_units("One two. Three four!  Five?\nSix seven.\n\n  Eight.")
    assert [u for u, _ in units] == ["One two.", "Three four!", "Five?", "Six seven.", "Eight."]
    assert [s for _, s in units] == [" ", " ", "\n", "\n", "\n"]


def test_split_units_of_nothing_is_empty():
    assert sf.split_units("") == []
    assert sf.split_units(" \n \n") == []


def test_chunks_cover_the_document_in_order_without_loss():
    doc = words(1000)
    chunks = sf.chunk_document(doc, 400, lambda t: len(t.split()))
    assert all(len(c.split()) <= 400 for c in chunks)
    assert len(chunks) == 3
    assert " ".join(chunks).split() == doc.split()


def test_a_short_document_is_one_chunk_equal_to_the_document():
    doc = "First line here.\nSecond line here."
    assert sf.chunk_document(doc, 400, lambda t: len(t.split())) == [doc]


def test_one_sentence_longer_than_the_budget_is_cut_by_words():
    doc = " ".join(f"w{i}" for i in range(900)) + "."
    chunks = sf.chunk_document(doc, 400, lambda t: len(t.split()))
    assert [len(c.split()) for c in chunks] == [400, 400, 100]
    assert " ".join(chunks).split() == doc.split()


def test_chunking_an_empty_document_gives_no_chunks():
    assert sf.chunk_document("  \n ", 400, lambda t: len(t.split())) == []


# ---- the claim is never cut ----------------------------------------------------------------------

def test_600_token_document_and_30_token_claim_keeps_all_30_claim_tokens():
    """The plan's edge case: a document plus claim over the model's 512 tokens is chunked, not truncated."""
    fake = FakeScorer(rule=lambda chunk, claim: 0.5)
    claim = " ".join(f"c{i}" for i in range(30))
    doc = words(600)
    res = sf.score_example(doc, claim, fake.as_scorer())
    assert res["n_chunks"] == 2
    assert len(fake.calls) == 2
    for chunk, seen_claim, n in fake.calls:
        assert seen_claim.split() == claim.split()      # all 30 claim tokens reach the model
        assert n <= MAX_LEN                             # and nothing is truncated
    assert res["claim_tokens"] == 30
    assert res["max_input_tokens"] <= MAX_LEN


def test_the_old_single_pass_does_cut_the_claim():
    """What the chunking prevents: one pass over 600 + 30 tokens exceeds 512, so the end (the claim) would go."""
    fake = FakeScorer()
    assert fake.pair_length(words(600), " ".join(f"c{i}" for i in range(30))) > MAX_LEN


def test_a_long_claim_shrinks_the_chunk_so_that_the_claim_still_fits():
    fake = FakeScorer(rule=lambda chunk, claim: 0.5)
    claim = " ".join(f"c{i}" for i in range(200))
    res = sf.score_example(words(1000), claim, fake.as_scorer())
    assert res["max_input_tokens"] <= MAX_LEN
    assert all(len(seen.split()) == 200 for _, seen, _ in fake.calls)
    assert res["n_chunks"] == 4                         # chunks of 300, not the default 400 (which would give 3)


def test_underestimated_token_counts_are_caught_and_rechunked():
    """If counting sentence by sentence undercounts the real input, the check on the real length shrinks the chunks."""
    class Tricky(FakeScorer):
        def pair_length(self, chunk, claim):
            return int(1.3 * len(chunk.split())) + len(claim.split()) + self.overhead   # the real length is 30% longer

    tricky = Tricky(rule=lambda chunk, claim: 0.5)
    res = sf.score_example(words(600), "a b c", tricky.as_scorer())
    assert res["max_input_tokens"] <= MAX_LEN
    assert max(len(chunk.split()) for chunk, _, _ in tricky.calls) <= 360     # 400 was tried and shrunk by 10%
    assert res["n_chunks"] == 2


def test_a_claim_that_cannot_fit_is_refused_not_cut():
    fake = FakeScorer()
    claim = " ".join(f"c{i}" for i in range(520))
    with pytest.raises(sf.InputTooLong) as e:
        sf.score_example(words(50), claim, fake.as_scorer())
    assert "520" in str(e.value)
    assert fake.calls == []


# ---- scores ------------------------------------------------------------------------------------

def test_the_score_is_the_maximum_over_chunks():
    claim = "the needle sentence"
    doc = words(500) + " the needle sentence. " + words(500, prefix="z")
    fake = FakeScorer()                                 # 0.9 only for the chunk that contains the claim text
    res = sf.score_example(doc, claim, fake.as_scorer())
    assert res["n_chunks"] >= 3
    assert res["p_max"] == 0.9
    assert sorted(res["chunk_probs"])[-1] == 0.9 and sorted(res["chunk_probs"])[0] == 0.1


def test_an_empty_summary_is_unsupported_and_flagged_without_calling_the_model():
    fake = FakeScorer()
    for empty in ("", "   ", "\n"):
        res = sf.score_example("Some article text.", empty, fake.as_scorer())
        assert res["p_max"] == 0.0 and res["flag"] == "empty_summary" and res["n_chunks"] == 0
    assert fake.calls == []


def test_an_empty_document_is_unsupported_and_flagged():
    fake = FakeScorer()
    res = sf.score_example("  ", "A claim.", fake.as_scorer())
    assert res["p_max"] == 0.0 and res["flag"] == "empty_document"
    assert fake.calls == []


def test_a_normal_example_has_no_flag():
    res = sf.score_example("A short article.", "A short article.", FakeScorer().as_scorer())
    assert res["flag"] == "" and res["n_chunks"] == 1


# ---- the data ----------------------------------------------------------------------------------

COLUMNS = ["dataset", "origin", "id", "doc", "summary", "model_name", "label", "cut"]


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def row(i, cut="test", origin="xsum", label="1", doc="An article.", summary="A claim."):
    return dict(dataset="Cao22", origin=origin, id=str(i), doc=doc, summary=summary, model_name="BART",
                label=label, cut=cut)


def test_load_rows_keeps_only_xsum_rows_of_the_split_in_file_order(tmp_path):
    p = tmp_path / "a.csv"
    write_csv(p, [row(1), row(2, origin="cnndm"), row(3, cut="val"), row(4, label="0"), row(5)])
    got = sf.load_rows(p, "test", expected=None)
    assert [r["id"] for r in got] == ["1", "4", "5"]
    assert [r["label"] for r in got] == [1, 0, 1]
    assert [r["row"] for r in got] == [0, 1, 2]


def test_load_rows_refuses_a_file_whose_counts_differ_from_the_validated_split(tmp_path):
    p = tmp_path / "a.csv"
    write_csv(p, [row(i) for i in range(3)])
    with pytest.raises(sf.UserError) as e:
        sf.load_rows(p, "test")
    assert "3" in str(e.value) and "558" in str(e.value)


def test_load_rows_names_a_missing_file_and_how_to_get_it(tmp_path):
    with pytest.raises(sf.UserError) as e:
        sf.load_rows(tmp_path / "nope.csv", "test")
    assert str(tmp_path / "nope.csv") in str(e.value) and "curl" in str(e.value)


def test_load_rows_names_missing_columns_and_bad_labels(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("origin,cut,doc\nxsum,test,x\n", encoding="utf-8")
    with pytest.raises(sf.UserError) as e:
        sf.load_rows(p, "test", expected=None)
    assert "summary" in str(e.value) and "label" in str(e.value)
    write_csv(p, [row(1, label="2")])
    with pytest.raises(sf.UserError) as e:
        sf.load_rows(p, "test", expected=None)
    assert "label" in str(e.value) and "2" in str(e.value)


# ---- the scoring loop --------------------------------------------------------------------------

def test_score_rows_writes_and_flushes_one_line_per_example_and_one_progress_line_per_50():
    rows = [dict(row=i, id=str(i), label=i % 2, doc="the claim is here.", summary="the claim is here." if i % 2 else "other words") for i in range(120)]
    sink, log = Recorder(), Recorder()
    fake = FakeScorer()
    res = sf.score_rows(rows, fake.as_scorer(), sink, log, chunk_tokens=400)
    assert len(res.records) == 120 and res.skipped == [] and res.remaining == 0
    # every JSON line is flushed straight after it is written
    kinds = [k for k, _ in sink.events]
    assert kinds == ["write", "flush"] * 120
    assert sum(1 for line in log.lines if line.startswith("[")) == 120
    progress = [line for line in log.lines if line.startswith("progress")]
    assert len(progress) == 2 and "50/120" in progress[0] and "100/120" in progress[1]
    first = json.loads(sink.events[0][1])
    assert {"row", "id", "label", "doc_key", "p_max", "chunk_probs", "n_chunks", "claim_tokens",
            "max_input_tokens", "seconds", "flag"} <= set(first)
    assert "doc" not in first and "summary" not in first       # the licence of the text is unknown: scores only


def test_score_rows_skips_a_claim_that_cannot_fit_and_says_which():
    rows = [dict(row=0, id="a", label=1, doc="x y z.", summary="x y"),
            dict(row=1, id="b", label=1, doc="x y z.", summary=" ".join("c" for _ in range(600))),
            dict(row=2, id="c", label=0, doc="x y z.", summary="q")]
    sink, log = Recorder(), Recorder()
    res = sf.score_rows(rows, FakeScorer().as_scorer(), sink, log)
    assert [r["row"] for r in res.records] == [0, 2]
    assert res.skipped == [1] and res.remaining == 0
    assert any(line.startswith("SKIP row 1") for line in log.lines)


# ---- balanced accuracy, threshold, intervals ---------------------------------------------------------

def test_balanced_accuracy_is_the_mean_of_the_two_recalls():
    labels = [1, 1, 1, 1, 0, 0]
    preds = [1, 1, 1, 0, 0, 1]          # recall of 1: 3/4; recall of 0: 1/2
    assert sf.balanced_accuracy(labels, preds) == pytest.approx(0.625)


def test_balanced_accuracy_needs_both_classes():
    with pytest.raises(sf.UserError):
        sf.balanced_accuracy([1, 1], [1, 0])


def test_predictions_use_a_strict_greater_than_like_minicheck():
    assert sf.predict([0.5, 0.5001, 0.4999], 0.5) == [0, 1, 0]


def test_threshold_is_picked_on_the_given_rows_and_ties_go_to_the_one_nearest_half():
    probs = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
    labels = [0, 0, 0, 1, 1, 1]
    t, ba = sf.choose_threshold(probs, labels)
    assert ba == 1.0
    assert 0.3 <= t < 0.7 and t == pytest.approx(0.5, abs=0.011)    # every t in [0.30, 0.69] is perfect; nearest to 0.5 wins


def test_threshold_choice_does_not_depend_on_the_test_rows():
    """The function takes only the rows it is given, so choosing on val cannot read test labels."""
    val_p, val_l = [0.2, 0.4, 0.6, 0.8], [0, 0, 1, 1]
    t1, _ = sf.choose_threshold(val_p, val_l)
    t2, _ = sf.choose_threshold(val_p, val_l)
    assert t1 == t2
    import inspect
    assert list(inspect.signature(sf.choose_threshold).parameters) == ["probs", "labels"]


def test_bootstrap_interval_is_reproducible_and_brackets_the_estimate():
    rng = random.Random(0)
    labels = [rng.randint(0, 1) for _ in range(300)]
    preds = [y if rng.random() < 0.75 else 1 - y for y in labels]
    keys = [str(i // 2) for i in range(300)]                  # two rows per document
    point = sf.balanced_accuracy(labels, preds)
    a = sf.bootstrap_interval(labels, preds, keys, resamples=400, seed=7)
    b = sf.bootstrap_interval(labels, preds, keys, resamples=400, seed=7)
    assert a == b
    lo, hi = a
    assert lo < point < hi and hi - lo < 0.2
    lo2, hi2 = sf.bootstrap_interval(labels, preds, None, resamples=400, seed=7)
    assert lo2 < point < hi2


def test_cluster_interval_is_wider_when_rows_of_one_document_agree():
    """Rows sharing a document and all right or all wrong together carry less information than independent rows."""
    rng = random.Random(1)
    labels, preds, keys = [], [], []
    for d in range(60):
        right = rng.random() < 0.7
        for _ in range(5):
            lab = rng.randint(0, 1)
            labels.append(lab)
            preds.append(lab if right else 1 - lab)
            keys.append(str(d))
    lo_c, hi_c = sf.bootstrap_interval(labels, preds, keys, resamples=600, seed=3)
    lo_e, hi_e = sf.bootstrap_interval(labels, preds, None, resamples=600, seed=3)
    assert (hi_c - lo_c) > (hi_e - lo_e)


# ---- the validation summary ------------------------------------------------------------------------

def make_scores(n, cut, seed, signal=0.8):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        lab = rng.randint(0, 1)
        p = min(max(rng.gauss(0.7 if lab else 0.3, 0.25) if rng.random() < signal else rng.random(), 0.0), 1.0)
        out.append(dict(row=i, id=str(i), label=lab, doc_key=f"d{i // 2}", p_max=p, chunk_probs=[p],
                        n_chunks=1, claim_tokens=10, max_input_tokens=100, seconds=1.0, flag=""))
    return out


def test_summarize_chooses_the_threshold_on_val_and_applies_it_to_test():
    val, test = make_scores(80, "val", 1), make_scores(60, "test", 2)
    out = sf.summarize(val, test, resamples=200, seed=1)
    t = out["threshold"]
    assert out["val"]["balanced_accuracy"] == pytest.approx(sf.balanced_accuracy(
        [r["label"] for r in val], sf.predict([r["p_max"] for r in val], t)))
    assert out["test"]["balanced_accuracy"] == pytest.approx(sf.balanced_accuracy(
        [r["label"] for r in test], sf.predict([r["p_max"] for r in test], t)))
    assert out["test"]["balanced_accuracy_at_0.5"] == pytest.approx(sf.balanced_accuracy(
        [r["label"] for r in test], sf.predict([r["p_max"] for r in test], 0.5)))
    assert out["test"]["n"] == 60 and out["val"]["n"] == 80
    lo, hi = out["test"]["interval_by_article"]
    assert lo <= out["test"]["balanced_accuracy"] <= hi


def test_summarize_threshold_ignores_the_test_labels():
    val, test = make_scores(80, "val", 1), make_scores(60, "test", 2)
    flipped = [dict(r, label=1 - r["label"]) for r in test]
    assert sf.summarize(val, test, resamples=50, seed=1)["threshold"] == sf.summarize(val, flipped, resamples=50, seed=1)["threshold"]


def test_summarize_counts_empty_summaries_separately():
    val, test = make_scores(40, "val", 1), make_scores(30, "test", 2)
    test[0] = dict(test[0], p_max=0.0, flag="empty_summary", n_chunks=0)
    out = sf.summarize(val, test, resamples=50, seed=1)
    assert out["test"]["empty_summaries"] == 1 and out["val"]["empty_summaries"] == 0


def test_an_article_is_its_aggrefact_id_not_the_hash_of_its_text():
    """Seven validation ids and four test ids carry two texts that differ by one character or by
    whitespace. They are one article, so the bootstrap must resample them together."""
    rows = make_scores(8, "test", 4)
    for i, r in enumerate(rows):
        r["id"] = f"article{i // 2}"            # 4 articles, two rows each
        r["doc_key"] = f"text{i}"                # but every row has its own text hash
    out = sf.describe(rows, 0.5, resamples=20, seed=1, with_intervals=True)
    assert out["n_articles"] == 4


def test_summarize_refuses_incomplete_files():
    val, test = make_scores(777, "val", 1), make_scores(557, "test", 2)
    with pytest.raises(sf.UserError) as e:
        sf.summarize(val, test, resamples=10, seed=1, expected=sf.EXPECTED)
    assert "557" in str(e.value) and "558" in str(e.value)


def test_read_scores_names_the_damaged_line(tmp_path):
    p = tmp_path / "s.jsonl"
    p.write_text(json.dumps({"row": 0, "p_max": 0.5, "label": 1}) + "\nnot json\n", encoding="utf-8")
    with pytest.raises(sf.UserError) as e:
        sf.read_scores(p)
    assert "line 2" in str(e.value)


# ---- the command line --------------------------------------------------------------------------------

def test_cli_missing_data_file_exits_1_with_one_line(tmp_path):
    r = subprocess.run([sys.executable, str(SCRIPT), "score", "--split", "val", "--data", str(tmp_path / "nope.csv"),
                        "--out", str(tmp_path / "o.jsonl")], capture_output=True, text=True)
    assert r.returncode == 1
    assert r.stderr.startswith("error:") and "nope.csv" in r.stderr
    assert "Traceback" not in r.stderr
    assert not (tmp_path / "o.jsonl").exists()


def test_cli_refuses_to_overwrite_without_resume(tmp_path):
    p, out = tmp_path / "a.csv", tmp_path / "o.jsonl"
    write_csv(p, [row(1, cut="val")])
    out.write_text("keep me\n", encoding="utf-8")
    r = subprocess.run([sys.executable, str(SCRIPT), "score", "--split", "val", "--data", str(p), "--out", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 1 and "--resume" in r.stderr
    assert out.read_text(encoding="utf-8") == "keep me\n"


class FailingHub(Exception):
    def __init__(self, status):
        super().__init__("secret internals https://hub/internal?token=abc")
        self.response = type("R", (), {"status_code": status})()


def test_a_failed_download_reports_the_model_id_and_the_http_status_only():
    msg = sf.download_failure("lytang/MiniCheck-Nope", FailingHub(404))
    assert msg == "could not download lytang/MiniCheck-Nope (HTTP 404)"
    assert "secret" not in msg and "token" not in msg


def test_a_failed_download_without_a_status_says_so_and_names_no_internals():
    msg = sf.download_failure("lytang/MiniCheck-Nope", OSError("no route /Users/ben/secret/path"))
    assert msg == "could not download lytang/MiniCheck-Nope (no HTTP status)"


# ---- the real tokenizer, when it is already cached ---------------------------------------------------

def real_tokenizer():
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(sf.MODEL_ID, revision=sf.REVISION, local_files_only=True)
    except Exception:  # noqa: BLE001 - no tokenizer in the cache: the test is skipped
        return None


def test_real_roberta_tokenizer_keeps_all_claim_tokens_of_a_600_token_document():
    tok = real_tokenizer()
    if tok is None:
        pytest.skip("MiniCheck-RoBERTa tokenizer is not in the local Hugging Face cache")
    scorer = sf.tokenizer_scorer(tok, lambda chunk, claim: 0.5, label="tokenizer only")
    doc = " ".join(["The council said the road would close for repairs on Monday morning."] * 70)
    claim = "The council has announced that the main road will be closed for several days next week for repairs."
    assert len(tok(doc, add_special_tokens=False)["input_ids"]) > 600
    claim_ids = tok(claim, add_special_tokens=False)["input_ids"]
    res = sf.score_example(doc, claim, scorer)
    assert res["n_chunks"] >= 2 and res["max_input_tokens"] <= 512
    for chunk in sf.chunk_document(doc, 400, scorer.count_tokens):
        ids = tok(chunk + tok.eos_token + claim, truncation=False)["input_ids"]
        assert ids[-len(claim_ids) - 1:-1] == claim_ids         # the claim sits whole before the final </s>
        assert len(ids) <= 512


# ---- main(), end to end with the fake scorer -------------------------------------------------------

def tiny_csv(tmp_path, cut="val", n=4):
    p = tmp_path / "a.csv"
    write_csv(p, [row(i, cut=cut, label=str(i % 2), doc="the claim is here. More text follows.",
                      summary="the claim is here." if i % 2 else "other words") for i in range(n)])
    return p


def fake_loader(_args):
    return FakeScorer().as_scorer()


def test_main_score_writes_every_row_and_a_meta_file(tmp_path):
    data, out, log = tiny_csv(tmp_path), tmp_path / "o.jsonl", Recorder()
    code = sf.main(["score", "--split", "val", "--data", str(data), "--out", str(out)], loader=fake_loader, log=log, expected=None)
    assert code == 0
    recs = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["row"] for r in recs] == [0, 1, 2, 3]
    assert [r["label"] for r in recs] == [0, 1, 0, 1]
    assert [r["p_max"] for r in recs] == [0.1, 0.9, 0.1, 0.9]
    meta = json.loads((tmp_path / "o.meta.json").read_text(encoding="utf-8"))
    assert meta["runs"][0]["scored"] == 4 and meta["runs"][0]["data_sha256"] == sf.sha256_of(data)
    assert any(line.startswith("scored: 4; skipped: 0") for line in log.lines)


def test_main_score_limit_and_resume_do_not_repeat_or_lose_rows(tmp_path):
    data, out = tiny_csv(tmp_path), tmp_path / "o.jsonl"
    args = ["score", "--split", "val", "--data", str(data), "--out", str(out)]
    assert sf.main(args + ["--limit", "2"], loader=fake_loader, log=Recorder(), expected=None) == 0
    assert len(out.read_text(encoding="utf-8").splitlines()) == 2
    assert sf.main(args + ["--resume"], loader=fake_loader, log=Recorder(), expected=None) == 0
    assert [json.loads(line)["row"] for line in out.read_text(encoding="utf-8").splitlines()] == [0, 1, 2, 3]
    before = out.read_text(encoding="utf-8")
    log = Recorder()
    assert sf.main(args + ["--resume"], loader=fake_loader, log=log, expected=None) == 0
    assert out.read_text(encoding="utf-8") == before
    assert any("to do: 0" in line for line in log.lines)


def test_main_score_rejects_a_bad_limit_and_a_start_past_the_end_before_loading_the_model(tmp_path):
    data, loaded = tiny_csv(tmp_path), []

    def spy(_args):
        loaded.append(1)
        return FakeScorer().as_scorer()

    for extra in (["--limit", "0"], ["--start", "9"], ["--start", "-1"]):
        code = sf.main(["score", "--split", "val", "--data", str(data), "--out", str(tmp_path / "o.jsonl")] + extra,
                       loader=spy, log=Recorder(), expected=None)
        assert code == 1
    assert loaded == [] and not (tmp_path / "o.jsonl").exists()


def test_main_summarize_writes_the_validation_json(tmp_path):
    val, test = make_scores(30, "val", 1), make_scores(24, "test", 2)
    vp, tp, out = tmp_path / "v.jsonl", tmp_path / "t.jsonl", tmp_path / "scorer_validation.json"
    vp.write_text("".join(json.dumps(r) + "\n" for r in val), encoding="utf-8")
    tp.write_text("".join(json.dumps(r) + "\n" for r in test), encoding="utf-8")
    log = Recorder()
    code = sf.main(["summarize", "--val", str(vp), "--test", str(tp), "--out", str(out), "--data", str(tmp_path / "none.csv"),
                    "--resamples", "50"], log=log, expected={"val": 30, "test": 24})
    assert code == 0
    got = json.loads(out.read_text(encoding="utf-8"))
    assert got["test"]["n"] == 24 and got["val"]["n"] == 30 and 0.01 <= got["threshold"] <= 0.99
    assert got["data"]["sha256"] is None                     # the data file was not there: recorded as unknown, no crash
    assert any(line.startswith("test balanced accuracy at that threshold") for line in log.lines)


def test_main_summarize_refuses_a_missing_or_short_score_file(tmp_path):
    assert sf.main(["summarize", "--val", str(tmp_path / "nope.jsonl"), "--test", str(tmp_path / "nope2.jsonl"),
                    "--out", str(tmp_path / "o.json")], log=Recorder()) == 1
    assert not (tmp_path / "o.json").exists()
    vp = tmp_path / "v.jsonl"
    vp.write_text("".join(json.dumps(r) + "\n" for r in make_scores(5, "val", 1)), encoding="utf-8")
    assert sf.main(["summarize", "--val", str(vp), "--test", str(vp), "--out", str(tmp_path / "o.json")],
                   log=Recorder()) == 1                      # default expected: 777 and 558 rows
    assert not (tmp_path / "o.json").exists()


# ---- the decision (task 2.3): is the scorer usable? ----------------------------------------------------

def validation_json(ba=0.7043, lo=0.6678, hi=0.7401, n=558, threshold=0.07, row_interval=None):
    """The parts of scorer_validation.json that the decision reads."""
    return {"threshold": threshold, "val": {"n": 777, "balanced_accuracy": 0.6823},
            "test": {"n": n, "n_articles": 479, "balanced_accuracy": ba,
                     "interval_by_article": [lo, hi], "interval_by_row": row_interval or [lo, hi]}}


def test_decide_accepts_a_scorer_above_both_limits():
    d = sf.decide(validation_json())
    assert d["usable"] is True and d["reasons"] == []


def test_decide_stops_when_balanced_accuracy_is_below_0_65():
    d = sf.decide(validation_json(ba=0.6499, lo=0.60, hi=0.70))
    assert d["usable"] is False and any("0.65" in r for r in d["reasons"])


def test_decide_stops_when_the_interval_includes_0_55():
    d = sf.decide(validation_json(ba=0.70, lo=0.54, hi=0.76))
    assert d["usable"] is False and any("0.55" in r for r in d["reasons"])


def test_decide_boundaries_follow_the_wording_of_the_rule():
    # "below 0.65" stops; exactly 0.65 does not. "the interval includes 0.55" stops; a lower bound of exactly 0.55 does.
    assert sf.decide(validation_json(ba=0.65, lo=0.60, hi=0.70))["usable"] is True
    assert sf.decide(validation_json(ba=0.70, lo=0.55, hi=0.76))["usable"] is False
    assert sf.decide(validation_json(ba=0.70, lo=0.5501, hi=0.76))["usable"] is True


def test_decide_reports_both_reasons_when_both_apply():
    d = sf.decide(validation_json(ba=0.60, lo=0.52, hi=0.68))
    assert len(d["reasons"]) == 2


def test_decide_reads_the_interval_over_articles_not_over_rows():
    d = sf.decide(validation_json(row_interval=[0.50, 0.80]))
    assert d["usable"] is True


def test_decide_refuses_a_summary_of_a_partial_test_split():
    with pytest.raises(sf.UserError) as e:
        sf.decide(validation_json(n=557), expected=sf.EXPECTED)
    assert "557" in str(e.value) and "558" in str(e.value)


@pytest.mark.parametrize("damaged", [{}, {"threshold": 0.07}, {"threshold": 0.07, "test": {}},
                                     {"threshold": 0.07, "test": {"n": 558, "balanced_accuracy": 0.7}},
                                     {"threshold": 0.07, "test": {"n": 558, "balanced_accuracy": "high",
                                                                  "interval_by_article": [0.6, 0.7]}}])
def test_decide_refuses_a_summary_without_the_numbers_it_needs(damaged):
    with pytest.raises(sf.UserError) as e:
        sf.decide(damaged)
    assert "summarize" in str(e.value)


def test_decision_line_carries_the_verdict_and_the_numbers():
    line = sf.decision_line(sf.decide(validation_json()))
    assert "\n" not in line
    for part in ("Decision 2.3", "USABLE", "0.7043", "0.6678", "0.7401", "n=558", "threshold 0.07", "0.65", "0.55"):
        assert part in line
    stop = sf.decision_line(sf.decide(validation_json(ba=0.60, lo=0.52, hi=0.68)))
    assert "STOP" in stop and "USABLE" not in stop and "0.6000" in stop


def write_validation(tmp_path, **kw):
    p = tmp_path / "scorer_validation.json"
    p.write_text(json.dumps(validation_json(**kw)), encoding="utf-8")
    return p


def test_main_decide_prints_the_line_and_exits_0_when_usable(tmp_path):
    log = Recorder()
    code = sf.main(["decide", "--validation", str(write_validation(tmp_path))], log=log, expected={"val": 777, "test": 558})
    assert code == 0 and len(log.lines) == 1 and log.lines[0].startswith("Decision 2.3: USABLE")


def test_main_decide_exits_1_and_says_stop_when_the_scorer_is_not_usable(tmp_path, capsys):
    log = Recorder()
    code = sf.main(["decide", "--validation", str(write_validation(tmp_path, ba=0.60, lo=0.52, hi=0.68))], log=log)
    assert code == 1 and log.lines[0].startswith("Decision 2.3: STOP")
    assert capsys.readouterr().err.startswith("error:")


def test_main_decide_check_needs_the_line_in_the_notes(tmp_path, capsys):
    v = write_validation(tmp_path)
    line = sf.decision_line(sf.decide(validation_json()))
    notes = tmp_path / "notes.md"
    args = ["decide", "--validation", str(v), "--check", "--notes", str(notes)]
    notes.write_text("## 2.3\n\nno decision yet\n", encoding="utf-8")
    assert sf.main(args, log=Recorder()) == 1
    assert "no line" in capsys.readouterr().err
    notes.write_text(f"## 2.3\n\n{line}\n", encoding="utf-8")
    assert sf.main(args, log=Recorder()) == 0
    notes.write_text(f"## 2.3\n\n**{line}**\n", encoding="utf-8")          # bold is still the line
    assert sf.main(args, log=Recorder()) == 0


def test_main_decide_check_refuses_a_line_from_other_numbers(tmp_path, capsys):
    v = write_validation(tmp_path)
    stale = sf.decision_line(sf.decide(validation_json(ba=0.7100, lo=0.6700, hi=0.7500)))
    notes = tmp_path / "notes.md"
    notes.write_text(f"{stale}\n", encoding="utf-8")
    assert sf.main(["decide", "--validation", str(v), "--check", "--notes", str(notes)], log=Recorder()) == 1
    assert "does not match" in capsys.readouterr().err


def test_main_decide_check_does_not_accept_the_line_quoted_inside_a_sentence(tmp_path):
    v = write_validation(tmp_path)
    line = sf.decision_line(sf.decide(validation_json()))
    notes = tmp_path / "notes.md"
    notes.write_text(f"The old text said: {line} but that was a draft.\n", encoding="utf-8")
    assert sf.main(["decide", "--validation", str(v), "--check", "--notes", str(notes)], log=Recorder()) == 1


def test_main_decide_check_fails_on_a_missing_validation_or_notes_file(tmp_path, capsys):
    assert sf.main(["decide", "--validation", str(tmp_path / "nope.json")], log=Recorder()) == 1
    assert "summarize" in capsys.readouterr().err
    v = write_validation(tmp_path)
    assert sf.main(["decide", "--validation", str(v), "--check", "--notes", str(tmp_path / "none.md")], log=Recorder()) == 1
    assert capsys.readouterr().err.startswith("error:")


def test_main_decide_refuses_a_validation_file_that_is_not_json(tmp_path, capsys):
    p = tmp_path / "scorer_validation.json"
    p.write_text("{not json", encoding="utf-8")
    assert sf.main(["decide", "--validation", str(p)], log=Recorder()) == 1
    err = capsys.readouterr().err
    assert err.startswith("error:") and "Traceback" not in err


def test_require_usable_scorer_returns_the_line_when_usable_and_present_in_the_notes(tmp_path):
    """The precondition that qwen_generate and the phase 4 summary share: one call, the line back."""
    v = write_validation(tmp_path)
    line = sf.decision_line(sf.decide(validation_json()))
    notes = tmp_path / "notes.md"
    notes.write_text(f"## 2.3\n\n{line}\n", encoding="utf-8")
    assert sf.require_usable_scorer(v, notes, {"val": 777, "test": 558}) == line


def test_require_usable_scorer_stops_on_a_stop_verdict_even_if_the_notes_hold_the_line(tmp_path):
    v = write_validation(tmp_path, ba=0.60, lo=0.52, hi=0.68)
    notes = tmp_path / "notes.md"
    notes.write_text(sf.decision_line(sf.decide(validation_json(ba=0.60, lo=0.52, hi=0.68))) + "\n", encoding="utf-8")
    with pytest.raises(sf.UserError) as e:
        sf.require_usable_scorer(v, notes, None)
    assert "not usable" in str(e.value)


def test_require_usable_scorer_refuses_notes_without_the_line_and_a_missing_validation_file(tmp_path):
    v = write_validation(tmp_path)
    notes = tmp_path / "notes.md"
    notes.write_text("nothing here\n", encoding="utf-8")
    with pytest.raises(sf.UserError) as e:
        sf.require_usable_scorer(v, notes, None)
    assert "Decision 2.3" in str(e.value)
    with pytest.raises(sf.UserError) as e:
        sf.require_usable_scorer(tmp_path / "nope.json", notes, None)
    assert "summarize" in str(e.value)


def test_the_committed_notes_hold_the_decision_for_the_committed_validation_file():
    """Phase 3 starts only when this passes: task 2.3's line is in the notes and matches scorer_validation.json."""
    validation = sf.RESULTS / "scorer_validation.json"
    if not validation.is_file():
        pytest.skip("scorer_validation.json is not in this checkout")
    assert sf.main(["decide", "--check"], log=Recorder()) == 0


# ---- a time budget: stop cleanly, count what is left, lose nothing ---------------------------------

class Ticker:
    """A clock that moves one second per call, so a budget in seconds is a budget in calls."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 1.0
        return self.t


def three_rows():
    return [dict(row=i, id=str(i), label=i % 2, doc="the claim is here.", summary="the claim is here.") for i in range(10)]


def test_score_rows_stops_at_the_time_budget_and_counts_the_rows_left():
    sink, log = Recorder(), Recorder()
    res = sf.score_rows(three_rows(), FakeScorer().as_scorer(), sink, log, wall_clock=Ticker(), max_seconds=9)
    done = len(res.records)
    assert 0 < done < 10
    assert res.remaining == 10 - done and res.skipped == []
    assert any("time budget" in line and str(10 - done) in line for line in log.lines)
    assert len(sink.lines if hasattr(sink, "lines") else [e for e in sink.events if e[0] == "write"]) == done


def test_score_rows_without_a_budget_does_everything():
    res = sf.score_rows(three_rows(), FakeScorer().as_scorer(), Recorder(), Recorder(), wall_clock=Ticker())
    assert len(res.records) == 10 and res.remaining == 0


def test_a_budget_always_lets_the_first_row_through():
    res = sf.score_rows(three_rows(), FakeScorer().as_scorer(), Recorder(), Recorder(), wall_clock=Ticker(), max_seconds=0.001)
    assert len(res.records) == 1 and res.remaining == 9


def test_main_max_seconds_slices_resume_to_the_same_file_as_one_run(tmp_path):
    data = tiny_csv(tmp_path, n=6)
    whole, sliced = tmp_path / "whole.jsonl", tmp_path / "sliced.jsonl"
    assert sf.main(["score", "--split", "val", "--data", str(data), "--out", str(whole)], loader=fake_loader,
                   log=Recorder(), expected=None) == 0
    base = ["score", "--split", "val", "--data", str(data), "--out", str(sliced)]
    # a budget of zero seconds still scores one row per slice: six slices finish six rows
    assert sf.main(base + ["--max-seconds", "0"], loader=fake_loader, log=Recorder(), expected=None) == 0
    for _ in range(5):
        assert sf.main(base + ["--max-seconds", "0", "--resume"], loader=fake_loader, log=Recorder(), expected=None) == 0

    def strip(path):
        return [{k: v for k, v in json.loads(line).items() if k != "seconds"} for line in path.read_text(encoding="utf-8").splitlines()]

    assert strip(sliced) == strip(whole)
    meta = json.loads((tmp_path / "sliced.meta.json").read_text(encoding="utf-8"))
    assert [r["scored"] for r in meta["runs"]] == [1] * 6 and meta["runs"][0]["remaining"] == 5 and meta["runs"][-1]["remaining"] == 0


def test_main_reports_skipped_and_remaining_separately(tmp_path):
    data, log = tiny_csv(tmp_path, n=3), Recorder()
    sf.main(["score", "--split", "val", "--data", str(data), "--out", str(tmp_path / "o.jsonl"), "--max-seconds", "0"],
            loader=fake_loader, log=log, expected=None)
    assert any(line.startswith("scored: 1; skipped: 0; remaining: 2") for line in log.lines)


def test_main_rejects_a_negative_budget(tmp_path):
    assert sf.main(["score", "--split", "val", "--data", str(tiny_csv(tmp_path)), "--out", str(tmp_path / "o.jsonl"),
                    "--max-seconds", "-1"], loader=fake_loader, log=Recorder(), expected=None) == 1


def test_the_budget_counts_wall_time_not_the_clock_that_stops_during_sleep():
    """On macOS perf_counter does not advance while the Mac sleeps, so a budget on it never ends a slice
    that was suspended. The budget uses the wall clock; the per-row seconds keep the other clock."""
    def frozen():                                         # a clock that does not move: the machine was asleep
        return 5.0

    res = sf.score_rows(three_rows(), FakeScorer().as_scorer(), Recorder(), Recorder(), clock=frozen,
                        wall_clock=Ticker(), max_seconds=4)
    assert 0 < len(res.records) < 10 and res.remaining > 0
    assert all(r["seconds"] == 0.0 for r in res.records)  # compute seconds are still measured on the sleep-blind clock
