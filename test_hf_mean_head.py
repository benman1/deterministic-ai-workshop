"""Task 1.1 of docs/hf_meanpool_plan.md: the mean-pooled head of the Qwen router repo, saved and loadable.

Fails at import until release/hf/qwen/fit_mean_head.py exists. Groups: (1) the saved head and its figures on the real
stored features; (2) the guards (test rows never reach the fit, the file is reproducible, bad input stops with a
clear message); (3) release/hf/qwen/mean_pooled_example.py run with a stand-in backbone, so the head file, the mask
average and the route names are exercised without the Qwen weights (Qwen3.5 does not load on this Mac).
"""
import hashlib
import json
import runpy
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
HF = HERE / "release" / "hf"
QWEN = HF / "qwen"
SOURCES = HF / "sources"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HF))
sys.path.insert(0, str(QWEN))

import fit_head as fh  # noqa: E402
import fit_mean_head as fmh  # noqa: E402
import meridian as m  # noqa: E402

ROUTES = m.ROUTES
HEAD = QWEN / "head_mean_pooled.safetensors"
RESULTS = QWEN / "results.json"
EXAMPLE = QWEN / "mean_pooled_example.py"
FEATURES = SOURCES / "qwen_features.npz"
ROWS_PATH = SOURCES / "meridian_triage.jsonl"
MANIFEST = SOURCES / "MANIFEST.md"


def _results() -> dict:
    return json.loads(RESULTS.read_text())


def _rows() -> list[dict]:
    return [json.loads(line) for line in ROWS_PATH.read_text().splitlines()]


def _features():
    with np.load(FEATURES, allow_pickle=False) as z:
        return z["mean"].copy()


def _read(path: Path) -> dict:
    from safetensors import safe_open

    with safe_open(str(path), framework="numpy") as f:
        return {"meta": f.metadata() or {}, "arrays": {k: f.get_tensor(k) for k in f.keys()}}


def _test_mask(rows):
    return np.array([r["split"] == "test" for r in rows])


def _labels(rows):
    return np.array([m.ROUTE_ID[r["label"]] for r in rows])


# ---- 1. the saved head ------------------------------------------------------------------------

def test_the_head_file_exists_and_has_the_shapes_of_a_bias_free_8_by_1024_head():
    assert HEAD.is_file(), "run release/hf/qwen/fit_mean_head.py"
    got = _read(HEAD)
    a = got["arrays"]
    assert sorted(a) == ["coef", "sigma", "temperature", "weight"], "no intercept or bias array may be saved"
    assert a["coef"].shape == (8, 1024) and a["coef"].dtype == np.float64
    assert a["weight"].shape == (8, 1024) and a["weight"].dtype == np.float64
    assert a["sigma"].shape == (1024,) and (a["sigma"] > 0).all()
    assert a["temperature"].shape == (1,)
    assert np.array_equal(a["weight"], a["coef"] / a["sigma"]), "weight is coef / sigma exactly"
    assert got["meta"]["routes"].split(",") == ROUTES
    assert got["meta"]["post_hoc"] == "true"


def test_the_file_and_the_features_alone_give_192_of_200_with_no_prediction_differing():
    rows = _rows()
    mask = _test_mask(rows)
    pred = fmh.predict_from_file(HEAD, _features()[mask])
    k = int((pred == _labels(rows)[mask]).sum())
    block = _results()["mean_pooled_head"]
    stored = _results()["comparison_rows"]["mean_pooled"]["test"]
    assert k == stored["k"] == 192 and block["test"] == {"k": 192, "n": 200}
    assert [ROUTES[i] for i in pred] == block["test_pred"]
    assert block["test_ids"] == [r["id"] for r in rows if r["split"] == "test"]
    assert block["differing_from_fit"] == 0
    cm = np.zeros((8, 8), int)
    for t, p in zip(_labels(rows)[mask], pred):
        cm[t, p] += 1
    assert cm.tolist() == stored["confusion_matrix"], "the file reproduces the stored confusion matrix, not only the count"


def test_the_results_block_carries_the_hash_the_post_hoc_flag_and_the_source_row():
    block = _results()["mean_pooled_head"]
    assert block["post_hoc"] is True
    assert block["file"] == "head_mean_pooled.safetensors"
    assert block["sha256"] == hashlib.sha256(HEAD.read_bytes()).hexdigest()
    assert block["bytes"] == HEAD.stat().st_size
    assert block["source"] == "comparison_rows.mean_pooled"
    assert block["features"]["sha256"] == _results()["features"]["sha256"] and block["features"]["array"] == "mean"
    row = _results()["comparison_rows"]["mean_pooled"]["head"]
    assert block["C"] == row["C"] and block["temperature"] == pytest.approx(row["temperature"])
    assert "post hoc" in block["note"]


def test_the_primary_head_and_its_figures_are_untouched():
    res = _results()
    assert res["test"]["k"] == 181 and res["files"]["head"] == "head.safetensors"
    assert res["cv"]["pooled"]["k"] == 1080 and res["comparison_rows"]["mean_pooled"]["cv"]["pooled"]["k"] == 1125
    assert "baselines" in res and "quantization" in res and "latency_ms" in res, "the keys added after fit_head.py survive"


# ---- 2. guards --------------------------------------------------------------------------------

def test_test_rows_never_reach_the_fit(tmp_path):
    rows, X = _rows(), _features()
    mask = _test_mask(rows)
    poisoned = X.copy()
    poisoned[mask] = np.random.default_rng(0).normal(size=poisoned[mask].shape).astype(np.float32) * 1e3
    a, head_a = fmh.fit(rows, X)
    b, head_b = fmh.fit(rows, poisoned)
    assert np.array_equal(head_a.clf.coef_, head_b.clf.coef_) and np.array_equal(head_a.sigma, head_b.sigma)
    assert a["head"]["C"] == b["head"]["C"] and a["head"]["temperature"] == b["head"]["temperature"]
    assert a["test"]["k"] == 192 and b["test"]["k"] != 192, "only the scoring sees the test rows"


def test_c_is_chosen_by_calibration_messages_with_the_primary_rule():
    res, _ = fmh.fit(_rows(), _features())
    h = res["head"]
    assert h["c_rule"] == fh.C_RULE and h["fit_intercept"] is False and h["centred"] is False
    best = max(r["calibration_correct"] for r in h["c_search"])
    assert [r["C"] for r in h["c_search"] if r["calibration_correct"] == best][0] == h["C"], "the smaller C wins a tie"
    assert h["calibration"]["n"] == 200 and h["train"]["n"] == 800


def test_running_the_fit_twice_leaves_the_file_and_the_results_byte_identical(tmp_path):
    results = tmp_path / "results.json"
    shutil.copy(RESULTS, results)
    outs = []
    for name in ("one", "two"):
        out = tmp_path / name
        assert fmh.main(["--out", str(out), "--results", str(results)]) == 0
        outs.append((out / "head_mean_pooled.safetensors").read_bytes())
        outs.append(results.read_bytes())
    assert outs[0] == outs[2], "the head file differs between two runs"
    assert outs[1] == outs[3], "results.json differs between two runs"
    assert outs[0] == HEAD.read_bytes() and outs[1] == RESULTS.read_bytes(), "the stored files are what the script writes"


def test_the_writer_gives_the_same_bytes_every_time_and_safetensors_reads_them(tmp_path):
    from safetensors.numpy import load_file, save_file

    arrays = {"b": np.random.default_rng(1).normal(size=(3, 5)), "a": np.array([1.5]), "c": np.zeros((0, 4))}
    meta = {"z": "1", "format": "f", "routes": "r", "pooling": "p", "post_hoc": "true", "m": "2"}
    blobs = set()
    for i in range(5):
        fmh.write_safetensors(tmp_path / f"w{i}.safetensors", arrays, meta)
        blobs.add((tmp_path / f"w{i}.safetensors").read_bytes())
    assert len(blobs) == 1, "the writer must not depend on dict order or on a hash seed"
    raw = blobs.pop()
    n = int.from_bytes(raw[:8], "little")
    assert n % 8 == 0
    header = json.loads(raw[8:8 + n])
    assert list(header["__metadata__"]) == sorted(meta) and [k for k in header if k != "__metadata__"] == ["a", "b", "c"]
    got = load_file(str(tmp_path / "w0.safetensors"))
    assert all(np.array_equal(got[k], arrays[k]) and got[k].dtype == np.float64 for k in arrays)
    # safetensors' own writer gives the same tensors, so the layout is the standard one
    save_file(arrays, str(tmp_path / "ref.safetensors"), metadata=meta)
    ref = load_file(str(tmp_path / "ref.safetensors"))
    assert all(np.array_equal(got[k], ref[k]) for k in arrays)


def test_the_head_file_has_its_metadata_and_tensors_in_sorted_order():
    raw = HEAD.read_bytes()
    n = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:8 + n])
    assert list(header["__metadata__"]) == sorted(header["__metadata__"])
    assert [k for k in header if k != "__metadata__"] == ["coef", "sigma", "temperature", "weight"]
    assert len(raw) == 8 + n + 8 * (8 * 1024 * 2 + 1024 + 1), "the file holds exactly its four float64 arrays"


def test_the_missing_features_file_stops_with_a_clear_message(tmp_path, capsys):
    code = fmh.main(["--features", str(tmp_path / "nope.npz"), "--out", str(tmp_path), "--results", str(RESULTS)])
    assert code == 1 and "nope.npz" in capsys.readouterr().err
    assert not (tmp_path / "head_mean_pooled.safetensors").exists()


def test_a_results_file_without_the_comparison_row_stops_and_is_left_alone(tmp_path, capsys):
    results = tmp_path / "results.json"
    data = _results()
    del data["comparison_rows"]["mean_pooled"]
    results.write_text(json.dumps(data, indent=2) + "\n")
    before = results.read_bytes()
    assert fmh.main(["--out", str(tmp_path), "--results", str(results)]) == 1
    assert "mean_pooled" in capsys.readouterr().err
    assert results.read_bytes() == before and not (tmp_path / "head_mean_pooled.safetensors").exists()


def test_a_stored_row_that_the_fit_does_not_reproduce_stops_before_anything_is_written(tmp_path, capsys):
    results = tmp_path / "results.json"
    data = _results()
    data["comparison_rows"]["mean_pooled"]["test"]["k"] = 191
    results.write_text(json.dumps(data, indent=2) + "\n")
    assert fmh.main(["--out", str(tmp_path), "--results", str(results)]) == 1
    err = capsys.readouterr().err
    assert "191" in err and "192" in err
    assert not (tmp_path / "head_mean_pooled.safetensors").exists()


def test_features_with_nan_are_refused(tmp_path):
    rows, X = _rows(), _features()
    X[3, 5] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        fmh.fit(rows, X)


def test_predict_from_file_refuses_a_wrong_width_and_a_missing_file(tmp_path):
    with pytest.raises(ValueError, match="1024"):
        fmh.predict_from_file(HEAD, np.zeros((2, 10), dtype=np.float32))
    with pytest.raises(FileNotFoundError, match="nope"):
        fmh.predict_from_file(tmp_path / "nope.safetensors", np.zeros((2, 1024), dtype=np.float32))


def test_predict_from_file_on_zero_messages_returns_no_predictions():
    assert fmh.predict_from_file(HEAD, np.zeros((0, 1024), dtype=np.float32)).shape == (0,)


# ---- 3. the example script --------------------------------------------------------------------

def test_the_example_is_15_lines_at_most_and_compiles():
    text = EXAMPLE.read_text()
    assert len(text.splitlines()) <= 15
    compile(text, str(EXAMPLE), "exec")
    assert "AutoModel" in text and "AutoTokenizer" in text and "attention_mask" in text


def _fake_transformers(features, padded: bool):
    """A stand-in backbone: the hidden state of message i is its saved mean feature at every real position (and
    garbage at the padding positions when padded), so the mask average must give back the saved feature."""
    import torch

    state = {"i": -1}

    class Tok:
        @classmethod
        def from_pretrained(cls, folder):
            return cls()

        def __call__(self, text, return_tensors=None):
            state["i"] = int(text.split("#")[1])
            n = 7
            mask = torch.ones(1, n + (3 if padded else 0), dtype=torch.long)
            if padded:
                mask[0, :3] = 0
            return {"input_ids": torch.zeros_like(mask), "attention_mask": mask}

    class Model:
        @classmethod
        def from_pretrained(cls, folder, dtype=None):
            assert dtype == torch.float32
            return cls()

        def eval(self):
            return self

        def __call__(self, input_ids, attention_mask):
            t = input_ids.shape[1]
            hidden = torch.from_numpy(features[state["i"]]).float().repeat(1, t, 1)
            hidden[0, attention_mask[0] == 0] = 1e6
            return types.SimpleNamespace(last_hidden_state=hidden)

    return types.SimpleNamespace(AutoTokenizer=Tok, AutoModel=Model)


@pytest.mark.parametrize("padded", [False, True])
def test_the_example_prints_the_stored_route_for_each_message(tmp_path, monkeypatch, capsys, padded):
    rows, X = _rows(), _features()
    idx = [i for i, r in enumerate(rows) if r["split"] == "test"][:12]
    stored = {r["id"]: r["pred"] for r in json.loads((QWEN / "test_predictions.json").read_text())}  # last-token head
    want = fmh.predict_from_file(HEAD, X[idx])
    shutil.copy(HEAD, tmp_path / "head_mean_pooled.safetensors")
    monkeypatch.setitem(sys.modules, "transformers", _fake_transformers(X, padded))
    monkeypatch.setattr(sys, "argv", ["mean_pooled_example.py", str(tmp_path)] + [f"msg #{i}" for i in idx])
    runpy.run_path(str(EXAMPLE), run_name="__main__")
    lines = capsys.readouterr().out.strip().splitlines()
    assert [ln.split(" | ")[0] for ln in lines] == [ROUTES[i] for i in want]
    assert len(stored) == 200


def test_the_example_with_no_messages_prints_nothing(tmp_path, monkeypatch, capsys):
    shutil.copy(HEAD, tmp_path / "head_mean_pooled.safetensors")
    monkeypatch.setitem(sys.modules, "transformers", _fake_transformers(_features(), False))
    monkeypatch.setattr(sys, "argv", ["mean_pooled_example.py", str(tmp_path)])
    runpy.run_path(str(EXAMPLE), run_name="__main__")
    assert capsys.readouterr().out == ""


def test_the_example_without_the_head_file_fails_with_the_file_name(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", _fake_transformers(_features(), False))
    monkeypatch.setattr(sys, "argv", ["mean_pooled_example.py", str(tmp_path), "msg #0"])
    with pytest.raises(Exception, match="head_mean_pooled"):
        runpy.run_path(str(EXAMPLE), run_name="__main__")
