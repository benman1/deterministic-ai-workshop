"""Task 2.2 of docs/hf_release_plan.md: package model B (bge-small-en-v1.5 plus the fitted 8-way logistic head) as one
`SentenceTransformer` with the modules Transformer, Pooling (CLS), Normalize and Dense(384 to 8, identity activation).
Fails at import until release/hf/package_bge.py exists.

The first groups test the building blocks on a tiny local BERT (no Hub, no network): the head file reader, the
reference logits, the assembled stack, the saved directory, the weight comparison, the one-at-a-time and batched
checks, the limits probe, the leak scan and the command-line guards that stop a run before a model loads. The last
group checks the real run: `release/hf/bge/package_check.log` and `package_check.json`."""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
HF = HERE / "release" / "hf"
BGE = HF / "bge"
SOURCES = HF / "sources"
sys.path.insert(0, str(HF))
sys.path.insert(0, str(HERE))

import meridian as m  # noqa: E402
import package_bge as pb  # noqa: E402
import train_router as tr  # noqa: E402
import verify_sources  # noqa: E402

torch = pytest.importorskip("torch")
pytest.importorskip("sentence_transformers")

HEAD = BGE / "head.safetensors"
FEATURES = BGE / "features.npz"
PREDICTIONS = BGE / "test_predictions.json"
RESULTS = BGE / "results.json"
LOG = BGE / "package_check.log"
SUMMARY = BGE / "package_check.json"
ROWS = SOURCES / "meridian_triage.jsonl"
MANIFEST = SOURCES / "MANIFEST.md"
PLAN = HERE / "docs" / "hf_release_plan.md"
BUNDLE = HERE / ".hf-bundle" / "model-bge"
ROUTES8 = m.ROUTES


# ---- a tiny local BERT: a real sentence-transformers Transformer module with no Hub access ------------------

WORDS = ["lost", "bag", "refund", "flight", "visa", "pay", "twice", "cancel", "delay", "seat", "late", "rude"]


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    from transformers import BertConfig, BertModel, BertTokenizerFast

    d = tmp_path_factory.mktemp("tinybert")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + WORDS
    (d / "vocab.txt").write_text("\n".join(vocab) + "\n")
    tok = BertTokenizerFast(vocab_file=str(d / "vocab.txt"))
    torch.manual_seed(7)
    cfg = BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                     intermediate_size=32, max_position_embeddings=64)
    BertModel(cfg).eval().save_pretrained(d)
    tok.save_pretrained(d)
    return d


def _word(tiny_dir):
    from sentence_transformers import models

    return models.Transformer(str(tiny_dir), max_seq_length=32)


def _head(dim=16, seed=3):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(8, dim)).astype(np.float32), rng.normal(size=8).astype(np.float32)


# ---- the head file ---------------------------------------------------------------------------------------

def test_real_head_file_reads_with_its_shapes_and_the_route_order_of_meridian():
    head = pb.read_head(HEAD)
    assert head["coef"].shape == (8, 384) and head["coef"].dtype == np.float32
    assert head["intercept"].shape == (8,) and head["intercept"].dtype == np.float32
    assert np.isfinite(head["coef"]).all() and np.isfinite(head["intercept"]).all()
    assert head["temperature"] > 0 and head["routes"] == m.ROUTES


def _save_head(path, coef, intercept, temperature=1.0, routes=None, drop=None):
    from safetensors.numpy import save_file

    arrays = {"coef": np.asarray(coef, np.float32), "intercept": np.asarray(intercept, np.float32),
              "temperature": np.array([temperature], np.float32)}
    if drop:
        del arrays[drop]
    save_file(arrays, str(path), metadata={"format": "meridian-router-bge-small-head",
                                           "routes": ",".join(routes or ROUTES8)})


@pytest.mark.parametrize("coef,intercept,temperature,routes,drop,word", [
    (np.ones((7, 4)), np.ones(8), 1.0, None, None, "shape"),
    (np.ones((8, 4)), np.ones(7), 1.0, None, None, "shape"),
    (np.full((8, 4), np.nan), np.ones(8), 1.0, None, None, "NaN"),
    (np.ones((8, 4)), np.full(8, np.inf), 1.0, None, None, "NaN"),
    (np.ones((8, 4)), np.ones(8), 0.0, None, None, "temperature"),
    (np.ones((8, 4)), np.ones(8), 1.0, list(reversed(ROUTES8)), None, "route"),
    (np.ones((8, 4)), np.ones(8), 1.0, None, "intercept", "intercept"),
])
def test_read_head_names_each_defect(tmp_path, coef, intercept, temperature, routes, drop, word):
    _save_head(tmp_path / "h.safetensors", coef, intercept, temperature, routes, drop)
    with pytest.raises(ValueError, match=word):
        pb.read_head(tmp_path / "h.safetensors")


def test_read_head_reports_a_missing_file_by_path(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.safetensors"):
        pb.read_head(tmp_path / "nope.safetensors")


# ---- the reference logits --------------------------------------------------------------------------------

def test_reference_logits_are_embeddings_times_coef_plus_intercept_in_float64():
    emb = np.arange(12, dtype=np.float32).reshape(3, 4)
    coef = np.arange(32, dtype=np.float32).reshape(8, 4) / 10
    b = np.arange(8, dtype=np.float32)
    ref = pb.reference_logits(emb, coef, b)
    assert ref.dtype == np.float64 and ref.shape == (3, 8)
    assert np.allclose(ref, emb.astype(np.float64) @ coef.astype(np.float64).T + b)


def test_reference_labels_on_the_real_test_rows_equal_the_stored_predictions():
    head = pb.read_head(HEAD)
    rows = [json.loads(line) for line in ROWS.read_text().splitlines()]
    with np.load(FEATURES, allow_pickle=False) as z:
        emb = z["embeddings"]
    test, idx = pb.test_rows(rows, json.loads(PREDICTIONS.read_text()))
    pos = {r["id"]: i for i, r in enumerate(rows)}
    ref = pb.reference_logits(emb[[pos[r["id"]] for r in test]], head["coef"], head["intercept"])
    assert len(test) == 200 and (ref.argmax(1) == idx).all()
    assert int((ref.argmax(1) == np.array([m.ROUTE_ID[r["label"]] for r in test])).sum()) == 194


def test_reference_logits_equal_sklearns_decision_function_of_the_refitted_head():
    """Fit again with the task 1.2 procedure on the saved features; the float32 head file reproduces sklearn."""
    rows = tr.load_rows(ROWS, MANIFEST)
    with np.load(FEATURES, allow_pickle=False) as z:
        X = z["embeddings"]
    split = np.array([r["split"] for r in rows])
    y = np.array([m.ROUTE_ID[r["label"]] for r in rows])
    _, _, clf = tr.choose_c(X[split == "train"], y[split == "train"], X[split == "calibration"], y[split == "calibration"])
    head = pb.read_head(HEAD)
    te = split == "test"
    sk, ours = clf.decision_function(X[te]), pb.reference_logits(X[te], head["coef"], head["intercept"])
    assert np.abs(sk - ours).max() < 1e-5 and (sk.argmax(1) == ours.argmax(1)).all()


def test_test_rows_requires_the_stored_predictions_to_be_the_test_ids_in_order():
    rows = [{"id": f"a-{i}", "split": "test" if i % 2 else "train", "label": "baggage_claim", "text": "x"} for i in range(6)]
    good = [{"id": "a-1", "pred": "refund_claim"}, {"id": "a-3", "pred": "baggage_claim"}, {"id": "a-5", "pred": "out_of_scope"}]
    got, idx = pb.test_rows(rows, good)
    assert [r["id"] for r in got] == ["a-1", "a-3", "a-5"] and idx.tolist() == [5, 0, 2]
    with pytest.raises(ValueError, match="ids"):
        pb.test_rows(rows, good[::-1])
    with pytest.raises(ValueError, match="ids"):
        pb.test_rows(rows, good[:2])
    with pytest.raises(ValueError, match="route"):
        pb.test_rows(rows, [{"id": "a-1", "pred": "teleport"}] + good[1:])


# ---- the disk floor --------------------------------------------------------------------------------------

def test_disk_floor_passes_at_the_floor_and_fails_one_byte_below():
    floor = int(1.0 * 1024 ** 3)
    pb.check_disk(floor, 1.0)
    with pytest.raises(RuntimeError, match="free"):
        pb.check_disk(floor - 1, 1.0)


def test_disk_floor_message_gives_both_numbers():
    with pytest.raises(RuntimeError, match=r"0\.50 GB.*1 GB"):
        pb.check_disk(int(0.5 * 1024 ** 3), 1.0)


# ---- the assembled stack ---------------------------------------------------------------------------------

def test_assemble_stacks_transformer_cls_pooling_normalize_and_an_identity_dense_with_a_bias(tiny_dir):
    coef, b = _head()
    model = pb.assemble(_word(tiny_dir), coef, b)
    names = [type(x).__name__ for x in model]
    assert names == ["Transformer", "Pooling", "Normalize", "Dense"]
    pool, dense = model[1], model[3]
    assert pool.get_pooling_mode_str() == "cls"
    assert isinstance(dense.activation_function, torch.nn.Identity)
    assert dense.linear.bias is not None
    assert model.get_sentence_embedding_dimension() == 8
    assert np.array_equal(dense.linear.weight.detach().numpy(), coef)
    assert np.array_equal(dense.linear.bias.detach().numpy(), b)


def test_assembled_model_output_is_the_normalised_cls_vector_times_the_head(tiny_dir):
    from transformers import AutoModel, AutoTokenizer

    coef, b = _head()
    model = pb.assemble(_word(tiny_dir), coef, b)
    bert, tok = AutoModel.from_pretrained(tiny_dir).eval(), AutoTokenizer.from_pretrained(tiny_dir)
    texts = ["lost bag", "refund flight twice", "visa"]
    got = model.encode(texts, batch_size=2)
    for text, row in zip(texts, got):
        with torch.no_grad():
            h = bert(**tok(text, return_tensors="pt")).last_hidden_state[0, 0]
        want = (h / h.norm()).numpy().astype(np.float64) @ coef.astype(np.float64).T + b
        assert np.abs(row - want).max() < 1e-5


def test_assemble_names_both_numbers_when_the_head_does_not_fit_the_encoder(tiny_dir):
    coef, b = _head(dim=20)
    with pytest.raises(ValueError, match=r"20.*16"):
        pb.assemble(_word(tiny_dir), coef, b)


# ---- the saved directory ---------------------------------------------------------------------------------

def test_save_model_writes_no_card_no_empty_directory_and_reloads_to_the_same_outputs(tmp_path, tiny_dir):
    from sentence_transformers import SentenceTransformer

    coef, b = _head()
    model = pb.assemble(_word(tiny_dir), coef, b)
    out = tmp_path / "model"
    files = pb.save_model(model, out)
    assert "README.md" not in [p.name for p in out.rglob("*")]
    assert not [p for p in out.rglob("*") if p.is_dir() and not any(p.iterdir())]
    assert {"modules.json", "config.json", "model.safetensors", "3_Dense/model.safetensors",
            "1_Pooling/config.json"} <= set(files)
    fresh = SentenceTransformer(str(out))
    texts = ["lost bag", "refund flight twice"]
    assert np.abs(fresh.encode(texts) - model.encode(texts)).max() < 1e-6


def test_save_model_refuses_a_directory_that_is_not_empty(tmp_path, tiny_dir):
    coef, b = _head()
    model = pb.assemble(_word(tiny_dir), coef, b)
    (tmp_path / "keep.txt").write_text("x")
    with pytest.raises(ValueError, match="not empty"):
        pb.save_model(model, tmp_path)
    assert (tmp_path / "keep.txt").read_text() == "x"


def test_dense_head_of_a_saved_directory_equals_the_head_file_exactly(tmp_path, tiny_dir):
    coef, b = _head()
    out = tmp_path / "model"
    pb.save_model(pb.assemble(_word(tiny_dir), coef, b), out)
    pb.check_saved_head(out, coef, b)  # no error
    with pytest.raises(RuntimeError, match="Dense"):
        pb.check_saved_head(out, coef * np.float32(1.001), b)
    with pytest.raises(RuntimeError, match="Dense"):
        pb.check_saved_head(out, coef, b + np.float32(1e-6))


# ---- the encoder weights against the Hub checkpoint ---------------------------------------------------------

def _tensors(path, **arrays):
    from safetensors.numpy import save_file

    save_file({k: np.asarray(v, np.float32) for k, v in arrays.items()}, str(path))


def test_encoder_comparison_counts_the_tensors_and_finds_zero_difference(tmp_path):
    a = np.arange(6).reshape(2, 3)
    _tensors(tmp_path / "saved.safetensors", w=a, b=a[0])
    _tensors(tmp_path / "hub.safetensors", w=a, b=a[0])
    assert pb.compare_encoder(tmp_path / "saved.safetensors", tmp_path / "hub.safetensors") == {
        "tensors": 2, "max_abs_diff": 0.0, "ignored_buffers": []}


def test_encoder_comparison_ignores_the_position_ids_buffer_only_when_it_is_a_plain_range(tmp_path):
    """transformers 4.57.6 does not save `embeddings.position_ids`; the Hub file has it as arange(512)."""
    a = np.arange(6).reshape(2, 3)
    _tensors(tmp_path / "saved.safetensors", w=a)
    _tensors(tmp_path / "hub.safetensors", w=a, **{"embeddings.position_ids": np.arange(8).reshape(1, 8)})
    got = pb.compare_encoder(tmp_path / "saved.safetensors", tmp_path / "hub.safetensors")
    assert got == {"tensors": 1, "max_abs_diff": 0.0, "ignored_buffers": ["embeddings.position_ids"]}
    _tensors(tmp_path / "hub2.safetensors", w=a, **{"embeddings.position_ids": np.arange(8)[::-1].reshape(1, 8)})
    with pytest.raises(RuntimeError, match="position_ids"):
        pb.compare_encoder(tmp_path / "saved.safetensors", tmp_path / "hub2.safetensors")


def test_encoder_comparison_demands_exact_equality_not_a_tolerance(tmp_path):
    a = np.ones((4, 4), np.float32)
    b = a.copy()
    b[3, 3] = np.nextafter(np.float32(1), np.float32(2))  # one unit in the last place
    _tensors(tmp_path / "saved.safetensors", w=b)
    _tensors(tmp_path / "hub.safetensors", w=a)
    with pytest.raises(RuntimeError, match="tensor w differs"):
        pb.compare_encoder(tmp_path / "saved.safetensors", tmp_path / "hub.safetensors")


def test_encoder_comparison_names_a_tensor_that_only_one_file_has(tmp_path):
    _tensors(tmp_path / "saved.safetensors", w=np.ones(2), extra=np.ones(2))
    _tensors(tmp_path / "hub.safetensors", w=np.ones(2), other=np.ones(2))
    with pytest.raises(RuntimeError, match="extra.*other|other.*extra"):
        pb.compare_encoder(tmp_path / "saved.safetensors", tmp_path / "hub.safetensors")


# ---- the one-at-a-time and the batched checks ----------------------------------------------------------------

class FakeModel:
    """encode(list, batch_size=...) returns the reference rows (plus a fixed offset) for the texts it is given."""

    def __init__(self, table, offset=0.0, flip=()):
        self.table, self.offset, self.flip, self.calls = table, offset, set(flip), []

    def encode(self, texts, batch_size=32, **kw):
        assert kw.get("show_progress_bar") is False and kw.get("convert_to_numpy") is True
        self.calls.append((len(texts), batch_size))
        out = np.stack([self.table[t] for t in texts]).astype(np.float32) + np.float32(self.offset)
        for i, t in enumerate(texts):
            if t in self.flip:
                out[i] = out[i][::-1]
        return out


def _table(n):
    rng = np.random.default_rng(11)
    ref = rng.normal(size=(n, 8))
    texts = [f"msg {i}" for i in range(n)]
    return texts, ref, ref.argmax(1), {t: r for t, r in zip(texts, ref)}


def test_run_single_prints_one_line_per_twenty_messages_and_reports_zero_disagreements():
    texts, ref, pred, table = _table(45)
    lines = []
    model = FakeModel(table)
    res = pb.run_single(model, texts, ref, pred, say=lines.append)
    assert [int(re.match(r"single +(\d+)/45", l).group(1)) for l in lines] == [20, 40, 45]
    assert all("disagreements 0" in l for l in lines)
    assert res["n"] == 45 and res["disagreements"] == 0 and res["max_abs_diff"] < 1e-6
    assert set(model.calls) == {(1, 1)}  # one message per call


def test_run_single_catches_a_scrambled_output_and_names_the_position():
    texts, ref, pred, table = _table(30)
    res = pb.run_single(FakeModel(table, flip={"msg 7"}), texts, ref, pred, say=lambda l: None)
    assert res["disagreements"] >= 1 and 7 in res["disagree_at"] and res["max_abs_diff"] > 0.1


def test_run_single_reports_a_logit_offset_that_keeps_every_label():
    texts, ref, pred, table = _table(30)
    res = pb.run_single(FakeModel(table, offset=0.01), texts, ref, pred, say=lambda l: None)
    assert res["disagreements"] == 0 and 0.009 < res["max_abs_diff"] < 0.011


def test_run_batched_covers_a_last_short_batch_with_one_line_per_batch():
    texts, ref, pred, table = _table(45)
    lines = []
    model = FakeModel(table)
    res = pb.run_batched(model, texts, ref, pred, say=lines.append, batch_size=20)
    assert model.calls == [(20, 20), (20, 20), (5, 20)]
    assert [int(re.match(r"batch +(\d+)/45", l).group(1)) for l in lines] == [20, 40, 45]
    assert res["n"] == 45 and res["disagreements"] == 0 and res["batch_size"] == 20


def test_both_checks_refuse_texts_and_reference_of_different_length():
    texts, ref, pred, table = _table(10)
    with pytest.raises(ValueError, match="10 texts but 9"):
        pb.run_single(FakeModel(table), texts, ref[:9], pred[:9], say=lambda l: None)
    with pytest.raises(ValueError, match="10 texts but 9"):
        pb.run_batched(FakeModel(table), texts, ref[:9], pred[:9], say=lambda l: None)


# ---- the limits probe ---------------------------------------------------------------------------------------

class LimitModel:
    max_seq_length = 256

    def encode(self, texts, **kw):
        # the text is cut after 256 words, so anything past it cannot change the output
        out = []
        for t in texts:
            w = t.split()[:256]
            out.append(np.array([len(w) % 7, 1, 0, 0, 0, 0, 0, 2], np.float32))
        return np.stack(out)


def test_probe_limits_reports_the_empty_message_and_the_truncation():
    lim = pb.probe_limits(LimitModel())
    assert lim["empty_message"]["finite"] is True and lim["empty_message"]["label"] in m.ROUTES
    assert lim["max_seq_length"] == 256
    assert lim["text_past_the_limit"]["max_abs_diff"] == 0.0 and lim["text_past_the_limit"]["ignored"] is True


# ---- the leak scan ------------------------------------------------------------------------------------------

def test_find_leaks_lists_a_local_path_and_a_token_shaped_string(tmp_path):
    (tmp_path / "ok.json").write_text('{"a": 1}')
    (tmp_path / "path.json").write_text('{"_name_or_path": "/Users/someone/model"}')
    (tmp_path / "tok.json").write_text('{"t": "hf_' + "A1" * 20 + '"}')
    (tmp_path / "vocab.txt").write_text("ben\nusers\n")
    found = pb.find_leaks(tmp_path)
    assert {f["path"] for f in found} == {"path.json", "tok.json"}


def test_find_leaks_is_empty_for_a_clean_directory(tmp_path):
    (tmp_path / "config.json").write_text('{"hidden_size": 384}')
    assert pb.find_leaks(tmp_path) == []


# ---- the saved directory's inventory ------------------------------------------------------------------------

def test_file_inventory_lists_every_file_with_size_and_sha256(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"abc")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.bin").write_bytes(b"")
    inv = pb.file_inventory(tmp_path)
    assert [f["path"] for f in inv] == ["a.txt", "sub/b.bin"]
    assert inv[0] == {"path": "a.txt", "bytes": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}


def test_file_inventory_of_a_missing_directory_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="nodir"):
        pb.file_inventory(tmp_path / "nodir")


# ---- the command line: guards that stop a run before a model loads --------------------------------------------

def _args(**extra):
    base = ["--rows", str(ROWS), "--manifest", str(MANIFEST), "--features", str(FEATURES), "--head", str(HEAD),
            "--predictions", str(PREDICTIONS)]
    for k, v in extra.items():
        base += [f"--{k.replace('_', '-')}", str(v)]
    return base


def test_build_refuses_a_non_empty_output_directory(tmp_path, capsys):
    out = tmp_path / "model"
    out.mkdir()
    (out / "keep.txt").write_text("x")
    assert pb.main(["build", "--out", str(out), "--min-free-gb", "0"] + _args()) == 1
    assert "not empty" in capsys.readouterr().err and (out / "keep.txt").read_text() == "x"


def test_build_refuses_when_the_disk_is_under_the_floor_and_writes_nothing(tmp_path, capsys):
    out = tmp_path / "model"
    assert pb.main(["build", "--out", str(out), "--min-free-gb", "100000"] + _args()) == 1
    err = capsys.readouterr().err
    assert "free" in err and "100000" in err and not out.exists()


def test_build_refuses_a_data_file_that_does_not_match_the_manifest(tmp_path, capsys):
    bad = tmp_path / "meridian_triage.jsonl"
    bad.write_bytes(ROWS.read_bytes() + b" ")
    args = ["build", "--out", str(tmp_path / "model"), "--min-free-gb", "0", "--rows", str(bad), "--manifest", str(MANIFEST),
            "--features", str(FEATURES), "--head", str(HEAD), "--predictions", str(PREDICTIONS)]
    assert pb.main(args) == 1
    assert "does not match the manifest" in capsys.readouterr().err and not (tmp_path / "model").exists()


def test_build_refuses_a_head_with_the_wrong_number_of_features(tmp_path, capsys):
    _save_head(tmp_path / "h.safetensors", np.ones((8, 5)), np.ones(8))
    args = ["build", "--out", str(tmp_path / "model"), "--min-free-gb", "0", "--rows", str(ROWS), "--manifest", str(MANIFEST),
            "--features", str(FEATURES), "--head", str(tmp_path / "h.safetensors"), "--predictions", str(PREDICTIONS)]
    assert pb.main(args) == 1
    assert "384" in capsys.readouterr().err and not (tmp_path / "model").exists()


def test_check_refuses_a_directory_that_does_not_exist(tmp_path, capsys):
    assert pb.main(["check", "--dir", str(tmp_path / "nodir"), "--summary", str(tmp_path / "s.json")] + _args()) == 1
    assert "nodir" in capsys.readouterr().err and not (tmp_path / "s.json").exists()


def test_check_refuses_a_scrambled_head_before_loading_a_model(tmp_path, capsys):
    """The stored predictions must agree with the head file; a head that does not reproduce them is stopped at once."""
    head = pb.read_head(HEAD)
    _save_head(tmp_path / "h.safetensors", head["coef"][::-1].copy(), head["intercept"])
    (tmp_path / "d").mkdir()
    args = ["check", "--dir", str(tmp_path / "d"), "--summary", str(tmp_path / "s.json"), "--rows", str(ROWS),
            "--manifest", str(MANIFEST), "--features", str(FEATURES), "--head", str(tmp_path / "h.safetensors"),
            "--predictions", str(PREDICTIONS)]
    assert pb.main(args) == 1
    assert "stored predictions" in capsys.readouterr().err and not (tmp_path / "s.json").exists()


def test_reading_the_unknown_subcommand_exits_with_usage(capsys):
    with pytest.raises(SystemExit):
        pb.main(["publish"])


# ---- the real run ----------------------------------------------------------------------------------------------

def _summary():
    return json.loads(SUMMARY.read_text())


def test_real_log_has_ten_single_lines_seven_batch_lines_and_zero_disagreements():
    text = LOG.read_text()
    single = re.findall(r"^single +(\d+)/200 .*disagreements (\d+)", text, re.M)
    batch = re.findall(r"^batch +(\d+)/200 .*disagreements (\d+)", text, re.M)
    assert [int(a) for a, _ in single] == list(range(20, 201, 20))
    assert [int(a) for a, _ in batch] == [32, 64, 96, 128, 160, 192, 200]
    assert {b for _, b in single} == {"0"} and {b for _, b in batch} == {"0"}
    assert "label disagreements 0 of 200" in text


def test_real_summary_agrees_with_the_files_it_was_computed_from():
    s = _summary()
    assert s["head"]["sha256"] == verify_sources.sha256_of(HEAD)
    assert s["features"]["sha256"] == verify_sources.sha256_of(FEATURES)
    assert s["data"]["sha256"] == verify_sources.sha256_of(ROWS)
    assert s["model"]["repo"] == tr.REPO and s["model"]["revision"] == tr.REVISION
    assert s["single"]["n"] == 200 and s["single"]["disagreements"] == 0 and s["single"]["max_abs_diff"] < 1e-3
    assert s["batched"]["n"] == 200 and s["batched"]["disagreements"] == 0 and s["batched"]["max_abs_diff"] < 1e-3
    assert s["reference"]["correct_of_200"] == json.loads(RESULTS.read_text())["test"]["k"] == 194


def test_real_summary_records_a_single_call_load_of_the_four_modules():
    s = _summary()
    assert s["load"]["call"] == "SentenceTransformer(<dir>)"
    assert s["load"]["modules"] == ["Transformer", "Pooling", "Normalize", "Dense"]
    assert s["config"]["output_dimension"] == 8 and s["config"]["max_seq_length"] == tr.MAX_LENGTH
    assert s["config"]["pooling"] == "cls" and s["config"]["dense"] == {
        "in_features": 384, "out_features": 8, "bias": True, "activation": "torch.nn.modules.linear.Identity"}


def test_real_summary_shows_the_dense_layer_and_the_encoder_equal_to_their_sources():
    s = _summary()
    assert s["dense_equals_head_file"] is True
    enc = s["encoder_vs_hub_checkpoint"]
    assert enc["max_abs_diff"] == 0.0 and enc["tensors"] > 100
    assert 33_000_000 < s["parameters"] < 34_000_000  # bge-small has 33.4M; the head adds 384 * 8 + 8


def test_real_summary_records_the_limits_and_the_temperature_for_the_card():
    s = _summary()
    assert s["limits"]["empty_message"]["finite"] is True
    assert s["limits"]["text_past_the_limit"]["ignored"] is True
    assert s["head"]["temperature"] == pytest.approx(pb.read_head(HEAD)["temperature"])
    assert s["head"]["output"] == "raw logits (the decision function); divide by temperature before softmax"


def test_real_summary_lists_every_saved_file_with_a_hash_and_no_leak():
    s = _summary()
    files = {f["path"]: f for f in s["files"]}
    assert {"modules.json", "config.json", "model.safetensors", "3_Dense/model.safetensors", "1_Pooling/config.json",
            "sentence_bert_config.json", "config_sentence_transformers.json", "tokenizer.json", "vocab.txt"} <= set(files)
    assert "README.md" not in files
    assert all(re.fullmatch(r"[0-9a-f]{64}", f["sha256"]) for f in files.values())
    assert 1.3e8 < files["model.safetensors"]["bytes"] < 1.4e8  # 33M float32 parameters
    assert s["leaks"] == []


@pytest.mark.skipif(not BUNDLE.is_dir(), reason=".hf-bundle/model-bge is gitignored and exists only where it was built")
def test_the_built_directory_still_matches_the_inventory_of_the_summary():
    """Task 2.3's builder adds a card, a NOTICE, a LICENSE and results.json beside the packaged files; the packaged
    files stay exactly the ones the summary lists."""
    builder_files = {"README.md", "NOTICE", "LICENSE", "results.json"}
    packaged = [f for f in pb.file_inventory(BUNDLE) if f["path"] not in builder_files]
    assert packaged == _summary()["files"]


def test_the_bundle_directory_is_gitignored():
    lines = [l.strip() for l in (HERE / ".gitignore").read_text().splitlines()]
    assert ".hf-bundle/" in lines


def test_the_plan_cites_the_real_check_in_task_2_2():
    line = next(l for l in PLAN.read_text().splitlines() if l.startswith("- [x] **2.2") or l.startswith("- [ ] **2.2"))
    assert "package_check.log" in line and "package_bge.py" in line
