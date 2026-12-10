"""Task 2.1 of docs/hf_release_plan.md: package model A (Qwen3.5-0.8B-Base plus the fitted 8-way head) as one
`AutoModelForSequenceClassification` model. Fails at import until release/hf/qwen/package_model.py exists.

The first groups test the building blocks with a tiny fake classifier (no Qwen weights, no network): the head
file reader, the folded `score` weight, the reference logits, the disk floor, the one-at-a-time and the
padded-batch checks, and the command-line guards that stop a run before a model loads. The last group checks
the real run: `release/hf/qwen/package_check.log` and `package_check.json`, written on Hetzner."""
import hashlib
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).parent
QWEN = HERE / "release" / "hf" / "qwen"
SOURCES = HERE / "release" / "hf" / "sources"
sys.path.insert(0, str(QWEN))
sys.path.insert(0, str(HERE / "release" / "hf"))
sys.path.insert(0, str(HERE))

import extract_features as ef  # noqa: E402
import meridian as m  # noqa: E402
import package_model as pm  # noqa: E402
import verify_sources  # noqa: E402

torch = pytest.importorskip("torch")

HEAD = QWEN / "head.safetensors"
PREDICTIONS = QWEN / "test_predictions.json"
FEATURES = SOURCES / "qwen_features.npz"
ROWS = SOURCES / "meridian_triage.jsonl"
MANIFEST = SOURCES / "MANIFEST.md"
RESULTS = QWEN / "results.json"
LOG = QWEN / "package_check.log"
SUMMARY = QWEN / "package_check.json"
PLAN = HERE / "docs" / "hf_release_plan.md"


# ---- a tiny stand-in for Qwen3_5ForSequenceClassification and its tokenizer --------------------------------

PAD = 248044


class FakeTok:
    """Words become ids 1..60; a message of w words has w tokens. Batches pad on the right with PAD."""

    pad_token_id = PAD

    def _ids(self, text):
        return [(sum(map(ord, w)) % 60) + 1 for w in text.split()] or [1]

    def __call__(self, text, return_tensors="pt", padding=False, add_special_tokens=True):
        if isinstance(text, str):
            return {"input_ids": torch.tensor([self._ids(text)])}
        rows = [self._ids(t) for t in text]
        width = max(len(r) for r in rows)
        ids = torch.tensor([r + [PAD] * (width - len(r)) for r in rows])
        mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows])
        return {"input_ids": ids, "attention_mask": mask}


class FakeBackbone(torch.nn.Module):
    def __init__(self, dim=8):
        super().__init__()
        torch.manual_seed(1)
        self.emb = torch.nn.Embedding(PAD + 1, dim)
        self.norm = torch.nn.LayerNorm(dim)

    def forward(self, input_ids=None, **kw):
        h = torch.cumsum(self.emb(input_ids), dim=1)  # a position depends only on the ones before it
        return SimpleNamespace(last_hidden_state=self.norm(h))


class FakeClassifier(torch.nn.Module):
    """Mirrors GenericForSequenceClassification: the rightmost token that is not the pad token, or the last
    position of a batch of one when pad_token_id is None."""

    def __init__(self, dim=8, labels=8, pad=None):
        super().__init__()
        self.model = FakeBackbone(dim)
        self.score = torch.nn.Linear(dim, labels, bias=False)
        self.config = SimpleNamespace(text_config=SimpleNamespace(pad_token_id=pad), id2label={}, label2id={})
        self.config.get_text_config = lambda: self.config.text_config

    def forward(self, input_ids=None, attention_mask=None, **kw):
        logits = self.score(self.model(input_ids=input_ids).last_hidden_state)
        pad = self.config.text_config.pad_token_id
        if pad is None:
            if input_ids.shape[0] != 1:
                raise ValueError("Cannot handle batch sizes > 1 if no padding token is defined.")
            last = torch.full((1,), -1)
        else:
            keep = (input_ids != pad).to(torch.int32)
            last = (torch.arange(input_ids.shape[-1], dtype=torch.int32) * keep).argmax(-1)
        return SimpleNamespace(logits=logits[torch.arange(input_ids.shape[0]), last])


ROUTES8 = list(m.ROUTES)


def _texts(n=40):
    return [("please help me with thing number %d today " % i) * (1 + i % 3) + "ok" * (i % 2) for i in range(n)]


def _fake_world(n=40, dim=8, seed=0):
    """A fake model whose score is a fitted-looking head, plus the matching reference logits and labels."""
    rng = np.random.default_rng(seed)
    coef = rng.normal(size=(8, dim))
    sigma = rng.uniform(0.5, 2.0, size=dim)
    model = FakeClassifier(dim=dim, pad=PAD).eval()
    weight = pm.score_weight(coef, sigma)
    with torch.no_grad():
        model.score.weight.copy_(torch.from_numpy(weight))
    tok = FakeTok()
    texts = _texts(n)
    last = np.stack([model.model(input_ids=tok(t)["input_ids"]).last_hidden_state[0, -1].detach().numpy() for t in texts])
    ref = pm.reference_logits(last, coef, sigma)
    return model, tok, texts, ref, ref.argmax(1)


# ---- the head file --------------------------------------------------------------------------------------

def test_real_head_file_reads_with_its_shapes_and_the_route_order_of_meridian():
    head = pm.read_head(HEAD)
    assert head["coef"].shape == (8, 1024) and head["sigma"].shape == (1024,)
    assert head["coef"].dtype == np.float64 and np.isfinite(head["coef"]).all()
    assert (head["sigma"] > 0).all() and head["temperature"] > 0
    assert head["routes"] == m.ROUTES


def _save_head(path, coef, sigma, temperature=1.0, routes=None):
    from safetensors.numpy import save_file

    save_file({"coef": np.asarray(coef, np.float64), "sigma": np.asarray(sigma, np.float64),
               "temperature": np.array([temperature])}, str(path),
              metadata={"format": "meridian-router-qwen3.5-0.8b-head", "routes": ",".join(routes or ROUTES8)})


@pytest.mark.parametrize("coef,sigma,routes,word", [
    (np.ones((7, 4)), np.ones(4), None, "shape"),
    (np.ones((8, 4)), np.ones(5), None, "shape"),
    (np.full((8, 4), np.nan), np.ones(4), None, "NaN"),
    (np.ones((8, 4)), np.array([1.0, 0.0, 1.0, 1.0]), None, "sigma"),
    (np.ones((8, 4)), np.array([1.0, -1.0, 1.0, 1.0]), None, "sigma"),
    (np.ones((8, 4)), np.ones(4), list(reversed(ROUTES8)), "route"),
])
def test_read_head_names_each_defect(tmp_path, coef, sigma, routes, word):
    _save_head(tmp_path / "h.safetensors", coef, sigma, routes=routes)
    with pytest.raises(ValueError, match=word):
        pm.read_head(tmp_path / "h.safetensors")


def test_read_head_reports_a_missing_file_by_path(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.safetensors"):
        pm.read_head(tmp_path / "nope.safetensors")


# ---- the folded score weight and the reference logits ------------------------------------------------------

def test_score_weight_is_coef_over_sigma_in_float32():
    coef = np.arange(32, dtype=np.float64).reshape(8, 4)
    sigma = np.array([1.0, 2.0, 4.0, 8.0])
    w = pm.score_weight(coef, sigma)
    assert w.dtype == np.float32 and w.shape == (8, 4)
    assert np.allclose(w, coef / sigma)


def test_score_weight_refuses_a_value_that_overflows_float32():
    with pytest.raises(ValueError, match="float32"):
        pm.score_weight(np.full((8, 4), 1e300), np.full(4, 1e-10))


def test_folded_weight_on_raw_features_equals_the_scaled_head_on_the_real_features():
    """`score(last)` with W' = coef / sigma equals `(last / sigma) @ coef.T` that the fitting script used."""
    head = pm.read_head(HEAD)
    with np.load(FEATURES, allow_pickle=False) as z:
        last = z["last"]
    w = pm.score_weight(head["coef"], head["sigma"])
    folded = last.astype(np.float32) @ w.T
    ref = pm.reference_logits(last, head["coef"], head["sigma"])
    assert np.abs(folded - ref).max() < 1e-3


def test_reference_labels_on_the_real_test_rows_equal_the_stored_predictions():
    head = pm.read_head(HEAD)
    rows = [json.loads(line) for line in ROWS.read_text().splitlines()]
    with np.load(FEATURES, allow_pickle=False) as z:
        last = z["last"]
    preds = json.loads(PREDICTIONS.read_text())
    test_rows, idx = pm.test_rows(rows, preds)
    pos = {r["id"]: i for i, r in enumerate(rows)}
    ref = pm.reference_logits(last[[pos[r["id"]] for r in test_rows]], head["coef"], head["sigma"])
    assert len(test_rows) == 200
    assert (ref.argmax(1) == idx).all()
    assert int((ref.argmax(1) == np.array([m.ROUTE_ID[r["label"]] for r in test_rows])).sum()) == 181


def test_test_rows_requires_the_stored_predictions_to_be_the_test_ids_in_order():
    rows = [{"id": f"a-{i}", "split": "test" if i % 2 else "train", "label": "baggage_claim", "text": "x"} for i in range(6)]
    good = [{"id": "a-1", "pred": "refund_claim"}, {"id": "a-3", "pred": "baggage_claim"}, {"id": "a-5", "pred": "out_of_scope"}]
    got, idx = pm.test_rows(rows, good)
    assert [r["id"] for r in got] == ["a-1", "a-3", "a-5"] and idx.tolist() == [5, 0, 2]
    with pytest.raises(ValueError, match="ids"):
        pm.test_rows(rows, good[::-1])
    with pytest.raises(ValueError, match="ids"):
        pm.test_rows(rows, good[:2])
    with pytest.raises(ValueError, match="route"):
        pm.test_rows(rows, [{"id": "a-1", "pred": "teleport"}] + good[1:])


# ---- the disk floor ---------------------------------------------------------------------------------------

def test_disk_floor_passes_at_the_floor_and_fails_one_byte_below():
    floor = int(5.5 * 1024 ** 3)
    pm.check_disk(floor, 5.5)
    with pytest.raises(RuntimeError, match="free"):
        pm.check_disk(floor - 1, 5.5)


def test_disk_floor_message_gives_both_numbers():
    with pytest.raises(RuntimeError, match=r"3\.00 GB.*5\.5 GB"):
        pm.check_disk(3 * 1024 ** 3, 5.5)


# ---- apply_head ---------------------------------------------------------------------------------------------

def test_apply_head_sets_the_weight_the_pad_token_and_the_labels():
    model = FakeClassifier(pad=None)
    w = np.random.default_rng(3).normal(size=(8, 8)).astype(np.float32)
    pm.apply_head(model, FakeTok(), w, ROUTES8)
    assert np.array_equal(model.score.weight.detach().numpy(), w)
    assert model.config.text_config.pad_token_id == PAD
    assert model.config.id2label == dict(enumerate(ROUTES8))
    assert model.config.label2id == {r: i for i, r in enumerate(ROUTES8)}


def test_apply_head_refuses_a_weight_of_the_wrong_shape_before_changing_anything():
    model = FakeClassifier(pad=None)
    before = model.score.weight.detach().clone()
    with pytest.raises(ValueError, match="shape"):
        pm.apply_head(model, FakeTok(), np.zeros((8, 9), np.float32), ROUTES8)
    assert torch.equal(model.score.weight.detach(), before)
    assert model.config.text_config.pad_token_id is None


def test_apply_head_refuses_a_tokenizer_whose_pad_token_is_not_the_planned_one():
    tok = FakeTok()
    tok.pad_token_id = 5
    with pytest.raises(ValueError, match="248044"):
        pm.apply_head(FakeClassifier(pad=None), tok, np.zeros((8, 8), np.float32), ROUTES8)


# ---- one message at a time ----------------------------------------------------------------------------------

def test_single_check_passes_with_zero_disagreements_and_logs_a_line_per_20():
    model, tok, texts, ref, pred = _fake_world(n=40)
    lines = []
    res = pm.run_single(model, tok, texts, ref, pred, say=lines.append, every=20)
    assert res["disagreements"] == 0 and res["n"] == 40 and res["max_abs_diff"] < 1e-3
    assert len(lines) == 2 and lines[0].startswith("single") and "20/40" in lines[0] and "40/40" in lines[1]


def test_single_check_logs_a_line_at_the_end_when_the_count_is_not_a_multiple():
    model, tok, texts, ref, pred = _fake_world(n=25)
    lines = []
    pm.run_single(model, tok, texts, ref, pred, say=lines.append, every=20)
    assert len(lines) == 2 and "25/25" in lines[-1]


def test_single_check_counts_every_label_that_differs_from_the_stored_prediction():
    model, tok, texts, ref, pred = _fake_world(n=40)
    wrong = pred.copy()
    wrong[[3, 17, 39]] = (wrong[[3, 17, 39]] + 1) % 8
    res = pm.run_single(model, tok, texts, ref, wrong, say=lambda s: None, every=20)
    assert res["disagreements"] == 3 and res["disagree_at"] == [3, 17, 39]


def test_single_check_catches_a_head_whose_sign_was_flipped():
    model, tok, texts, ref, pred = _fake_world(n=40)
    with torch.no_grad():
        model.score.weight.mul_(-1)
    res = pm.run_single(model, tok, texts, ref, pred, say=lambda s: None, every=20)
    assert res["disagreements"] > 10 and res["max_abs_diff"] > 1e-3


def test_single_check_stops_when_available_memory_falls_under_the_floor():
    model, tok, texts, ref, pred = _fake_world(n=40)

    def starved():
        return dict(avail_mb=100.0, swap_used_mb=0.0, anon_mb=0.0, rss_mb=0.0, peak_mb=0.0, file_mb=0.0, measured=True)

    with pytest.raises(RuntimeError, match="available memory 100 MB"):
        pm.run_single(model, tok, texts, ref, pred, say=lambda s: None, every=20, resources=starved)


def test_single_check_refuses_inputs_of_different_lengths():
    model, tok, texts, ref, pred = _fake_world(n=40)
    with pytest.raises(ValueError, match="39 texts but 40"):
        pm.run_single(model, tok, texts[:39], ref, pred, say=lambda s: None, every=20)


# ---- padded batches -----------------------------------------------------------------------------------------

def test_batched_check_agrees_with_the_one_at_a_time_check_in_the_fake():
    model, tok, texts, ref, pred = _fake_world(n=40)
    lines = []
    res = pm.run_batched(model, tok, texts, ref, pred, batch_size=4, say=lines.append, every=20)
    assert res["disagreements"] == 0 and res["max_abs_diff"] < 1e-3 and res["batch_size"] == 4
    assert len(lines) == 2 and lines[0].startswith("batch") and "20/40" in lines[0]


def test_batched_check_refuses_a_model_with_no_pad_token_in_its_config():
    model, tok, texts, ref, pred = _fake_world(n=8)
    model.config.text_config.pad_token_id = None
    with pytest.raises(ValueError, match="pad_token_id"):
        pm.run_batched(model, tok, texts, ref, pred, batch_size=4, say=lambda s: None, every=20)


def test_batched_check_covers_a_last_short_batch():
    model, tok, texts, ref, pred = _fake_world(n=10)
    res = pm.run_batched(model, tok, texts, ref, pred, batch_size=4, say=lambda s: None, every=20)
    assert res["n"] == 10 and res["disagreements"] == 0


def test_batched_check_catches_a_flipped_head():
    model, tok, texts, ref, pred = _fake_world(n=40)
    with torch.no_grad():
        model.score.weight.mul_(-1)
    res = pm.run_batched(model, tok, texts, ref, pred, batch_size=4, say=lambda s: None, every=20)
    assert res["disagreements"] > 10


# ---- comparison of the saved tensors with the Hub checkpoint --------------------------------------------------

def _write_checkpoint(path, tensors):
    from safetensors.torch import save_file

    save_file({k: v.clone() for k, v in tensors.items()}, str(path))


class FakeVision(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = torch.nn.Linear(3, 3)
        self.language_model = torch.nn.Linear(3, 3)


class FakePackaged(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(2)
        self.model = FakeVision()
        self.score = torch.nn.Linear(3, 8, bias=False)


def _ckpt_of(model, tmp_path, extra=None):
    tensors = {k: v for k, v in model.state_dict().items() if not k.startswith("score")}
    tensors.update(extra or {})
    _write_checkpoint(tmp_path / "ckpt.safetensors", tensors)
    return tmp_path / "ckpt.safetensors"


def test_compare_with_checkpoint_counts_both_towers_and_finds_zero_difference(tmp_path):
    model = FakePackaged()
    ckpt = _ckpt_of(model, tmp_path, extra={"mtp.fc.weight": torch.zeros(2)})
    got = pm.compare_with_checkpoint(model, ckpt, prefixes=("model.language_model.", "model.visual."))
    assert got == {"model.language_model.": {"tensors": 2, "max_abs_diff": 0.0},
                   "model.visual.": {"tensors": 2, "max_abs_diff": 0.0}}


def test_compare_with_checkpoint_demands_exact_equality_not_a_tolerance(tmp_path):
    model = FakePackaged()
    ckpt = _ckpt_of(model, tmp_path)
    with torch.no_grad():
        model.model.visual.weight[0, 0] += 1e-7
    with pytest.raises(RuntimeError, match="model.visual.weight"):
        pm.compare_with_checkpoint(model, ckpt, prefixes=("model.language_model.", "model.visual."))


def test_compare_with_checkpoint_reads_whole_tensors_not_only_the_first_rows(tmp_path):
    model = FakePackaged()
    with torch.no_grad():
        model.model.language_model.weight.copy_(torch.arange(9.0).reshape(3, 3))
    ckpt = _ckpt_of(model, tmp_path)
    with torch.no_grad():
        model.model.language_model.weight[2, 2] += 0.5  # the last row of a matrix
    with pytest.raises(RuntimeError, match="language_model.weight"):
        pm.compare_with_checkpoint(model, ckpt, prefixes=("model.language_model.",))


def test_check_weights_takes_a_prefix_and_keeps_language_model_as_the_default(tmp_path):
    model = FakePackaged()
    ckpt = _ckpt_of(model, tmp_path)
    assert ef.check_weights(model, ckpt)[0] == 2
    assert ef.check_weights(model, ckpt, prefix="model.visual.")[0] == 2
    with pytest.raises(RuntimeError, match="no model.nothing"):
        ef.check_weights(model, ckpt, prefix="model.nothing.")


# ---- the saved directory ----------------------------------------------------------------------------------

def test_file_inventory_lists_every_file_with_size_and_sha256(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"abc")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.bin").write_bytes(b"")
    inv = pm.file_inventory(tmp_path)
    assert [f["path"] for f in inv] == ["a.txt", "sub/b.bin"]
    assert inv[0] == {"path": "a.txt", "bytes": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}
    assert inv[1]["bytes"] == 0


def test_file_inventory_of_a_missing_directory_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="nodir"):
        pm.file_inventory(tmp_path / "nodir")


# ---- the command line: guards that stop a run before a model loads ---------------------------------------------

def _args(tmp_path, **extra):
    base = ["--rows", str(ROWS), "--manifest", str(MANIFEST), "--features", str(FEATURES), "--head", str(HEAD),
            "--predictions", str(PREDICTIONS)]
    for k, v in extra.items():
        base += [f"--{k.replace('_', '-')}", str(v)]
    return base


def test_build_refuses_a_non_empty_output_directory(tmp_path, capsys):
    out = tmp_path / "model"
    out.mkdir()
    (out / "keep.txt").write_text("x")
    assert pm.main(["build", "--out", str(out), "--min-free-gb", "0"] + _args(tmp_path)) == 1
    assert "not empty" in capsys.readouterr().err and (out / "keep.txt").read_text() == "x"


def test_build_refuses_when_the_disk_is_under_the_floor_and_writes_nothing(tmp_path, capsys):
    out = tmp_path / "model"
    assert pm.main(["build", "--out", str(out), "--min-free-gb", "100000"] + _args(tmp_path)) == 1
    err = capsys.readouterr().err
    assert "free" in err and "100000" in err and not out.exists()


def test_build_refuses_a_data_file_that_does_not_match_the_manifest(tmp_path, capsys):
    bad = tmp_path / "meridian_triage.jsonl"
    bad.write_bytes(ROWS.read_bytes() + b" ")
    args = ["build", "--out", str(tmp_path / "model"), "--min-free-gb", "0", "--rows", str(bad), "--manifest", str(MANIFEST),
            "--features", str(FEATURES), "--head", str(HEAD), "--predictions", str(PREDICTIONS)]
    assert pm.main(args) == 1
    assert "does not match the manifest" in capsys.readouterr().err and not (tmp_path / "model").exists()


def test_build_refuses_a_head_with_the_wrong_shape(tmp_path, capsys):
    _save_head(tmp_path / "h.safetensors", np.ones((8, 5)), np.ones(5))
    args = ["build", "--out", str(tmp_path / "model"), "--min-free-gb", "0", "--rows", str(ROWS), "--manifest", str(MANIFEST),
            "--features", str(FEATURES), "--head", str(tmp_path / "h.safetensors"), "--predictions", str(PREDICTIONS)]
    assert pm.main(args) == 1
    assert "1024" in capsys.readouterr().err


def test_check_refuses_a_directory_that_does_not_exist(tmp_path, capsys):
    assert pm.main(["check", "--dir", str(tmp_path / "nodir"), "--summary", str(tmp_path / "s.json")] + _args(tmp_path)) == 1
    assert "nodir" in capsys.readouterr().err and not (tmp_path / "s.json").exists()


def test_check_refuses_a_scrambled_head_before_loading_a_model(tmp_path, capsys):
    """The stored predictions must agree with the head file; a head that does not reproduce them is stopped at once."""
    head = pm.read_head(HEAD)
    _save_head(tmp_path / "h.safetensors", head["coef"][::-1].copy(), head["sigma"])
    (tmp_path / "d").mkdir()
    args = ["check", "--dir", str(tmp_path / "d"), "--summary", str(tmp_path / "s.json"), "--rows", str(ROWS),
            "--manifest", str(MANIFEST), "--features", str(FEATURES), "--head", str(tmp_path / "h.safetensors"),
            "--predictions", str(PREDICTIONS)]
    assert pm.main(args) == 1
    assert "stored predictions" in capsys.readouterr().err and not (tmp_path / "s.json").exists()


def test_reading_the_unknown_subcommand_exits_with_usage(capsys):
    with pytest.raises(SystemExit):
        pm.main(["publish"])


# ---- the real run ----------------------------------------------------------------------------------------------

def _summary():
    return json.loads(SUMMARY.read_text())


def test_real_log_has_ten_single_lines_ten_batch_lines_and_zero_disagreements():
    text = LOG.read_text()
    single = re.findall(r"^single +(\d+)/200 .*disagreements (\d+)", text, re.M)
    batch = re.findall(r"^batch +(\d+)/200 .*disagreements (\d+)", text, re.M)
    assert [int(a) for a, _ in single] == list(range(20, 201, 20))
    assert [int(a) for a, _ in batch] == list(range(20, 201, 20))
    assert {b for _, b in single} == {"0"} and {b for _, b in batch} == {"0"}
    assert "label disagreements 0 of 200" in text


def test_real_summary_agrees_with_the_files_it_was_computed_from():
    s = _summary()
    assert s["head"]["sha256"] == hashlib.sha256(HEAD.read_bytes()).hexdigest()
    assert s["features"]["sha256"] == verify_sources.sha256_of(FEATURES)
    assert s["data"]["sha256"] == verify_sources.sha256_of(ROWS)
    assert s["model"]["repo"] == ef.REPO and s["model"]["revision"] == ef.REVISION
    assert s["single"]["n"] == 200 and s["single"]["disagreements"] == 0 and s["single"]["max_abs_diff"] < 1e-3
    assert s["batched"]["n"] == 200 and s["batched"]["disagreements"] == 0
    assert s["reference"]["correct_of_200"] == json.loads(RESULTS.read_text())["test"]["k"] == 181


def test_real_summary_shows_the_language_model_and_vision_tower_equal_to_the_hub_checkpoint():
    w = _summary()["weights_vs_hub_checkpoint"]
    assert w["model.language_model."] == {"tensors": 320, "max_abs_diff": 0.0}
    assert w["model.visual."] == {"tensors": 153, "max_abs_diff": 0.0}
    assert _summary()["parameters"] == 852994112


def test_real_summary_records_a_float32_single_call_load_with_the_planned_config():
    s = _summary()
    assert s["load"]["call"] == "AutoModelForSequenceClassification.from_pretrained(<dir>)"
    assert s["load"]["dtype"] == "torch.float32" and s["load"]["missing_keys"] == [] and s["load"]["unexpected_keys"] == []
    assert s["config"]["architectures"] == ["Qwen3_5ForSequenceClassification"]
    assert s["config"]["pad_token_id"] == 248044 and s["config"]["id2label"] == {str(i): r for i, r in enumerate(m.ROUTES)}


def test_real_summary_lists_every_saved_file_with_a_hash_and_a_plausible_weight_size():
    files = {f["path"]: f for f in _summary()["files"]}
    assert "config.json" in files and "tokenizer.json" in files
    weights = [f for p, f in files.items() if p.endswith(".safetensors")]
    assert weights and all(re.fullmatch(r"[0-9a-f]{64}", f["sha256"]) for f in files.values())
    assert 3.3e9 < sum(f["bytes"] for f in weights) < 3.5e9  # 852,994,112 float32 parameters


def test_the_plan_cites_the_real_check_in_task_2_1():
    text = PLAN.read_text()
    line = next(l for l in text.splitlines() if l.startswith("- [x] **2.1") or l.startswith("- [ ] **2.1"))
    assert "package_check.log" in line
    assert "safe_serialization=True" not in line  # save_pretrained has no such argument in transformers 5.27.0


# ---- the reference against the fitting script's own sklearn head ------------------------------------------------

@pytest.fixture(scope="module")
def refit():
    """The primary head fitted again by fit_head.run_split on the real features (about 30 s), as sklearn's
    LogisticRegression with the scale. Its decision_function is what task 2.1 calls the fitting script's logits."""
    import fit_head as fh

    rows = fh.tr.load_rows(ROWS, MANIFEST)
    last, _, _ = fh.load_features(FEATURES, rows)
    _, fitted, _ = fh.run_split(rows, last)
    return rows, last, fitted


def test_reference_logits_equal_sklearns_decision_function_of_the_refitted_head(refit):
    rows, last, fitted = refit
    test = np.array([r["split"] == "test" for r in rows])
    head = pm.read_head(HEAD)
    sk = fitted.decision_function(last[test])
    ours = pm.reference_logits(last[test], head["coef"], head["sigma"])
    assert sk.shape == (200, 8) and fitted.clf.fit_intercept is False
    assert np.abs(sk - ours).max() < 1e-9
    assert (sk.argmax(1) == ours.argmax(1)).all()


def test_the_folded_float32_weight_on_raw_features_matches_sklearn_within_the_plan_tolerance(refit):
    rows, last, fitted = refit
    test = np.array([r["split"] == "test" for r in rows])
    w = pm.score_weight(fitted.clf.coef_, fitted.sigma)
    folded = last[test].astype(np.float32) @ w.T
    assert np.abs(folded - fitted.decision_function(last[test])).max() < pm.TOL
