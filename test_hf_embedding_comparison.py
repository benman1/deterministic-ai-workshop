"""Task 1.9 of docs/hf_release_plan.md: Qwen3-Embedding-0.6B as a comparison row beside the bge-small head.

Four groups. (1) The building blocks of release/hf/embedding_comparison.py on synthetic data (no model
download). (2) `main` with fake encoders on a temporary copy of the real sources and results.json. (3) The
failures that must stop the run before any model loads. (4) The diagnostic from the plan: the real
release/hf/bge/results.json carries `comparison_rows["qwen3_embedding_0.6b"]`, and every number in it is recomputed
here from the saved features. Groups 1 to 3 fail at import until the script exists; group 4 fails until it has run.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "release" / "hf"))
import embedding_comparison as ec  # noqa: E402
import meridian as m  # noqa: E402
import train_router as tr  # noqa: E402

BGE = HERE / "release" / "hf" / "bge"
SOURCES = HERE / "release" / "hf" / "sources"
KEY = "qwen3_embedding_0.6b"


# ---- synthetic data and fake encoders ---------------------------------------------------------

def synthetic(dim=16, seed=1, noise=0.15):
    """8 routes; per route 4 train, 2 calibration and 2 test scenarios of 5 variants each."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(8, dim))
    rows, feats = [], []
    for ri, route in enumerate(tr.ROUTES):
        for si in range(8):
            split = "train" if si < 4 else "calibration" if si < 6 else "test"
            for v in range(5):
                rows.append({"label": route, "scenario": f"s{si:02d}", "variant": v + 1,
                             "text": f"{route} {si} {v}", "id": f"{route[:3]}-s{si:02d}-{v + 1}",
                             "split": split})
                feats.append(centres[ri] + rng.normal(scale=noise, size=dim))
    X = np.array(feats, dtype=np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return rows, X


SMALL = {"train": 160, "calibration": 80, "test": 80}


class FakeEncoder:
    """Stands in for a sentence-transformers model: a fixed vector per route, plus noise keyed on the text."""

    def __init__(self, rows, dim=24, noise=0.2):
        rng = np.random.default_rng(7)
        self.centre = {r: rng.normal(size=dim) for r in tr.ROUTES}
        self.route_of = {r["text"]: r["label"] for r in rows}
        self.dim, self.noise, self.calls = dim, noise, []

    def encode(self, texts, batch_size=16):
        self.calls.append((len(texts), batch_size))
        out = []
        for t in texts:
            seed = int(hashlib.sha256(t.encode()).hexdigest()[:8], 16)
            v = self.centre[self.route_of[t]] + np.random.default_rng(seed).normal(scale=self.noise, size=self.dim)
            out.append(v / np.linalg.norm(v))
        return np.array(out, dtype=np.float32)


def real_rows():
    return tr.load_rows()


# ---- measure_latency --------------------------------------------------------------------------

def test_measure_latency_times_n_messages_one_at_a_time_after_a_warmup():
    seen = []
    out = ec.measure_latency(lambda t: seen.append(t), [f"m{i}" for i in range(12)], n=10, warmup=2)
    assert out["n"] == 10 and out["batch_size"] == 1
    assert len(seen) == 2 + 10          # the warmup passes are run and not counted
    assert out["median_ms"] >= 0 and out["p95_ms"] >= out["median_ms"]


def test_measure_latency_takes_the_first_n_messages_in_order():
    seen = []
    ec.measure_latency(lambda t: seen.append(t), [f"m{i}" for i in range(12)], n=5, warmup=1)
    assert seen == ["m0"] + ["m0", "m1", "m2", "m3", "m4"]


def test_measure_latency_logs_one_flushed_line_per_ten_messages():
    lines = []
    ec.measure_latency(lambda t: None, [f"m{i}" for i in range(30)], n=30, warmup=0, log=lines.append)
    assert len(lines) == 3 and lines[0].startswith("latency") and "10/30" in lines[0] and "30/30" in lines[2]


def test_measure_latency_refuses_fewer_messages_than_asked_for():
    with pytest.raises(ValueError, match=r"needs 100 messages.*got 7"):
        ec.measure_latency(lambda t: None, ["x"] * 7, n=100)


# ---- embed ------------------------------------------------------------------------------------

def test_embed_returns_one_row_per_message_in_order_with_a_line_per_chunk():
    rows, _ = synthetic()
    enc = FakeEncoder(rows)
    lines = []
    X = ec.embed(enc, [r["text"] for r in rows], chunk=100, batch_size=8, log=lines.append)
    assert X.shape == (len(rows), 24) and X.dtype == np.float32
    np.testing.assert_allclose(X, enc.encode([r["text"] for r in rows]))
    assert len(lines) == 4 and lines[-1].startswith("embedded") and "320/320" in lines[-1]   # 100, 200, 300, 320
    assert enc.calls[0] == (100, 8)


def test_embed_stops_on_a_nan_vector_and_on_a_wrong_row_count():
    class Broken:
        def __init__(self, mode):
            self.mode = mode

        def encode(self, texts, batch_size=16):
            X = np.ones((len(texts) - (self.mode == "short"), 4), dtype=np.float32)
            if self.mode == "nan":
                X[0, 0] = np.nan
            return X

    with pytest.raises(ValueError, match="NaN"):
        ec.embed(Broken("nan"), ["a", "b"], chunk=2)
    with pytest.raises(ValueError, match=r"2 messages.*1 vector"):
        ec.embed(Broken("short"), ["a", "b"], chunk=2)
    with pytest.raises(ValueError, match="no messages"):
        ec.embed(Broken("ok"), [], chunk=2)


# ---- features file ----------------------------------------------------------------------------

def test_features_round_trip_and_carry_the_model_revision_and_the_data_hash(tmp_path):
    rows, X = synthetic()
    p = tmp_path / "f.npz"
    ec.save_features(p, rows, X, revision="abc", data_sha256="d" * 64)
    np.testing.assert_array_equal(ec.load_features(p, rows, revision="abc", data_sha256="d" * 64), X)
    z = np.load(p, allow_pickle=False)           # no pickle: the file loads with it switched off
    assert set(z.files) == {"ids", "embeddings", "revision", "data_sha256"}


def test_load_features_refuses_features_made_by_another_revision_or_for_other_data(tmp_path):
    rows, X = synthetic()
    p = tmp_path / "f.npz"
    ec.save_features(p, rows, X, revision="abc", data_sha256="d" * 64)
    with pytest.raises(ValueError, match=r"revision 'abc'.*'xyz'.*--reembed"):
        ec.load_features(p, rows, revision="xyz", data_sha256="d" * 64)
    with pytest.raises(ValueError, match=r"different data.*--reembed"):
        ec.load_features(p, rows, revision="abc", data_sha256="e" * 64)


def test_load_features_names_the_first_row_whose_id_differs(tmp_path):
    rows, X = synthetic()
    swapped = list(rows)
    swapped[3], swapped[4] = swapped[4], swapped[3]
    p = tmp_path / "f.npz"
    ec.save_features(p, swapped, X, revision="abc", data_sha256="d" * 64)
    with pytest.raises(ValueError, match="row 3"):
        ec.load_features(p, rows, revision="abc", data_sha256="d" * 64)


def test_save_features_refuses_a_row_count_mismatch_and_nan(tmp_path):
    rows, X = synthetic()
    with pytest.raises(ValueError, match="320 messages"):
        ec.save_features(tmp_path / "f.npz", rows, X[:-1], revision="abc", data_sha256="d" * 64)
    Y = X.copy()
    Y[5, 2] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        ec.save_features(tmp_path / "f.npz", rows, Y, revision="abc", data_sha256="d" * 64)
    assert not (tmp_path / "f.npz").exists()


# ---- build_row --------------------------------------------------------------------------------

META = {"machine": "test machine", "threads": 2, "date": "2026-12-09T00:00:00+00:00", "versions": {"torch": "x"},
        "data": {"file": "f", "sha256": "d" * 64}, "features": {"file": "x.npz", "sha256": "f" * 64}}
LAT = {"n": 100, "median_ms": 600.0, "p95_ms": 700.0, "batch_size": 1}


def test_build_row_uses_the_head_procedure_of_task_1_2_and_is_labelled_unpublished():
    rows, X = synthetic()
    res, _ = tr.fit_and_score(rows, X, expected=SMALL)
    row = ec.build_row(rows, X, LAT, {**LAT, "median_ms": 30.0}, META, expected=SMALL)
    assert row["test"] == res["test"] and row["head"] == res["head"]
    assert row["published"] is False and "cannot select the release" in row["decision"]
    assert row["source_script"] == "release/hf/embedding_comparison.py"
    assert (HERE / row["source_script"]).is_file()
    assert row["latency"] == LAT and row["reference_latency"]["median_ms"] == 30.0


def test_build_row_names_the_model_the_licence_and_how_the_text_was_embedded():
    rows, X = synthetic()
    row = ec.build_row(rows, X, LAT, LAT, META, expected=SMALL)
    mo = row["model"]
    assert mo["repo"] == "Qwen/Qwen3-Embedding-0.6B" and mo["revision"] == ec.REVISION
    assert mo["parameters"] == 595776512 and mo["pooling"] == "last token" and mo["max_length"] == 256
    assert mo["licence"].startswith("Apache-2.0") and mo["dtype"] == "float32"
    assert "no instruction" in mo["query_instruction"].lower()
    assert mo["dimensions"] == X.shape[1]


def test_build_row_refuses_features_that_do_not_match_the_rows():
    rows, X = synthetic()
    with pytest.raises(ValueError, match="320 messages"):
        ec.build_row(rows, X[:-1], LAT, LAT, META, expected=SMALL)


# ---- add_comparison_row -----------------------------------------------------------------------

def test_add_comparison_row_creates_the_dict_and_keeps_every_other_key(tmp_path):
    p = tmp_path / "results.json"
    p.write_text(json.dumps({"test": {"k": 194}, "cv": {"a": 1}, "baselines": [1, 2]}))
    ec.add_comparison_row(p, KEY, {"k": 1})
    got = json.loads(p.read_text())
    assert got == {"test": {"k": 194}, "cv": {"a": 1}, "baselines": [1, 2], "comparison_rows": {KEY: {"k": 1}}}
    assert [q.name for q in tmp_path.iterdir()] == ["results.json"]       # no temp file left


def test_add_comparison_row_replaces_only_its_own_key_and_a_rerun_is_stable(tmp_path):
    p = tmp_path / "results.json"
    p.write_text(json.dumps({"comparison_rows": {"other": {"k": 9}, KEY: {"k": 0}}}))
    ec.add_comparison_row(p, KEY, {"k": 1})
    first = p.read_bytes()
    assert json.loads(first)["comparison_rows"] == {"other": {"k": 9}, KEY: {"k": 1}}
    ec.add_comparison_row(p, KEY, {"k": 1})
    assert p.read_bytes() == first


def test_add_comparison_row_fails_clearly_on_a_missing_file_bad_json_and_a_non_dict(tmp_path):
    with pytest.raises(FileNotFoundError, match="results.json"):
        ec.add_comparison_row(tmp_path / "results.json", KEY, {})
    p = tmp_path / "results.json"
    p.write_text("{not json")
    with pytest.raises(ValueError, match="not valid JSON"):
        ec.add_comparison_row(p, KEY, {})
    assert p.read_text() == "{not json"
    p.write_text(json.dumps({"comparison_rows": [1, 2]}))
    with pytest.raises(ValueError, match="comparison_rows.*list"):
        ec.add_comparison_row(p, KEY, {})
    assert json.loads(p.read_text()) == {"comparison_rows": [1, 2]}


# ---- main with fake encoders, on a temporary copy of the real files ---------------------------

def _work(tmp_path):
    work = tmp_path / "work"
    if not work.exists():
        shutil.copytree(SOURCES, work / "sources")
        shutil.copy(BGE / "results.json", work / "results.json")
    return work


def _argv(work, *extra):
    return ["--rows", str(work / "sources" / "meridian_triage.jsonl"),
            "--manifest", str(work / "sources" / "MANIFEST.md"),
            "--features", str(work / "qwen3_embedding_features.npz"),
            "--results", str(work / "results.json"), *extra]


def _fakes(rows):
    return lambda: (FakeEncoder(rows), FakeEncoder(rows, dim=8))


def test_main_embeds_scores_times_and_writes_the_row_without_touching_other_keys(tmp_path, capsys):
    work = _work(tmp_path)
    rows = real_rows()
    before = json.loads((work / "results.json").read_text())
    before.pop("comparison_rows", None)
    assert ec.main(_argv(work), make_encoders=_fakes(rows)) == 0
    after = json.loads((work / "results.json").read_text())
    row = after["comparison_rows"][KEY]
    assert {k: v for k, v in after.items() if k != "comparison_rows"} == before
    assert row["test"]["n"] == 200 and row["latency"]["n"] == 100 and row["reference_latency"]["n"] == 100
    assert row["features"]["sha256"] == hashlib.sha256((work / "qwen3_embedding_features.npz").read_bytes()).hexdigest()
    out = capsys.readouterr().out
    assert out.count("embedded") == 12 and out.count("latency") >= 20      # 1,200 / 100; 10 per timing, two timings
    assert "test " in out and "/200" in out


def test_main_reuses_saved_features_so_the_second_run_embeds_nothing(tmp_path, capsys):
    work = _work(tmp_path)
    rows = real_rows()
    assert ec.main(_argv(work), make_encoders=_fakes(rows)) == 0
    first = json.loads((work / "results.json").read_text())["comparison_rows"][KEY]
    capsys.readouterr()
    assert ec.main(_argv(work), make_encoders=_fakes(rows)) == 0
    out = capsys.readouterr().out
    assert out.count("embedded") == 0 and "reusing" in out
    second = json.loads((work / "results.json").read_text())["comparison_rows"][KEY]
    assert second["test"] == first["test"] and second["head"] == first["head"]
    assert ec.main(_argv(work, "--reembed"), make_encoders=_fakes(rows)) == 0
    assert capsys.readouterr().out.count("embedded") == 12


# ---- failures stop the run before any model is loaded ----------------------------------------

def _never_loaded():
    raise AssertionError("a model was loaded although the run should have stopped first")


def test_main_stops_with_a_clear_message_when_results_json_is_missing(tmp_path, capsys):
    work = _work(tmp_path)
    (work / "results.json").unlink()
    assert ec.main(_argv(work), make_encoders=_never_loaded) == 1
    err = capsys.readouterr().err
    assert "results.json" in err and "train_router.py" in err


def test_main_stops_on_tampered_data_and_leaves_results_untouched(tmp_path, capsys):
    work = _work(tmp_path)
    f = work / "sources" / "meridian_triage.jsonl"
    f.write_bytes(f.read_bytes() + b"\n")
    keep = (work / "results.json").read_bytes()
    assert ec.main(_argv(work), make_encoders=_never_loaded) == 1
    err = capsys.readouterr().err
    assert "meridian_triage.jsonl" in err and "hash" in err
    assert (work / "results.json").read_bytes() == keep


def test_main_stops_when_results_json_was_written_for_other_data(tmp_path, capsys):
    work = _work(tmp_path)
    res = json.loads((work / "results.json").read_text())
    res["data"]["sha256"] = "0" * 64
    (work / "results.json").write_text(json.dumps(res))
    keep = (work / "results.json").read_bytes()
    assert ec.main(_argv(work), make_encoders=_never_loaded) == 1
    assert "different data" in capsys.readouterr().err
    assert (work / "results.json").read_bytes() == keep


def test_main_stops_when_saved_features_are_for_another_revision_and_leaves_results_untouched(tmp_path, capsys):
    work = _work(tmp_path)
    rows = real_rows()
    X = FakeEncoder(rows).encode([r["text"] for r in rows])
    ec.save_features(work / "qwen3_embedding_features.npz", rows, X, revision="old", data_sha256=_sha(work))
    keep = (work / "results.json").read_bytes()
    assert ec.main(_argv(work), make_encoders=_never_loaded) == 1
    err = capsys.readouterr().err
    assert "revision 'old'" in err and "--reembed" in err
    assert (work / "results.json").read_bytes() == keep


def test_main_stops_when_a_model_returns_nan_and_writes_nothing(tmp_path, capsys):
    work = _work(tmp_path)
    rows = real_rows()

    class Nan(FakeEncoder):
        def encode(self, texts, batch_size=16):
            X = super().encode(texts, batch_size)
            X[0, 0] = np.nan
            return X

    keep = (work / "results.json").read_bytes()
    assert ec.main(_argv(work), make_encoders=lambda: (Nan(rows), FakeEncoder(rows))) == 1
    assert "NaN" in capsys.readouterr().err
    assert (work / "results.json").read_bytes() == keep
    assert not (work / "qwen3_embedding_features.npz").exists()


def _sha(work):
    return hashlib.sha256((work / "sources" / "meridian_triage.jsonl").read_bytes()).hexdigest()


# ---- the diagnostic from the plan: the real run ----------------------------------------------

@pytest.fixture(scope="module")
def real():
    path = BGE / "results.json"
    assert path.exists(), f"{path} does not exist"
    data = json.loads(path.read_text())
    assert KEY in data.get("comparison_rows", {}), "no comparison row: run release/hf/embedding_comparison.py"
    return data


@pytest.fixture(scope="module")
def features():
    rows = real_rows()
    sha = hashlib.sha256((SOURCES / "meridian_triage.jsonl").read_bytes()).hexdigest()
    return rows, ec.load_features(ec.FEATURES_PATH, rows, revision=ec.REVISION, data_sha256=sha)


def test_real_row_is_labelled_a_comparison_and_names_its_source_script(real):
    row = real["comparison_rows"][KEY]
    assert row["published"] is False and "cannot select the release" in row["decision"]
    assert row["source_script"] == "release/hf/embedding_comparison.py" and (HERE / row["source_script"]).is_file()
    assert row["model"]["repo"] == "Qwen/Qwen3-Embedding-0.6B" and row["model"]["revision"] == ec.REVISION
    assert row["model"]["parameters"] == 595776512 and row["model"]["licence"].startswith("Apache-2.0")


def test_real_row_uses_the_same_data_and_splits_as_the_bge_head(real):
    row = real["comparison_rows"][KEY]
    assert row["data"]["sha256"] == real["data"]["sha256"]
    assert row["data"]["split_sizes"] == real["data"]["split_sizes"] == {"train": 800, "calibration": 200, "test": 200}
    assert row["head"]["c_search"] and [c["C"] for c in row["head"]["c_search"]] == [c["C"] for c in real["head"]["c_search"]]


def test_real_row_counts_and_intervals_are_recomputed_from_the_saved_features(real, features):
    rows, X = features
    res, _ = tr.fit_and_score(rows, X)
    row = real["comparison_rows"][KEY]
    assert row["test"] == res["test"] and row["head"] == res["head"]
    t = row["test"]
    assert t["n"] == 200 and 0 < t["k"] <= 200 and t["wilson"] == [float(v) for v in m.wilson(t["k"], 200)]
    assert t["cluster_ci"][0] <= t["accuracy"] <= t["cluster_ci"][1]


def test_real_row_has_latency_for_both_models_on_this_machine_with_one_message_per_call(real):
    row = real["comparison_rows"][KEY]
    for name in ("latency", "reference_latency"):
        lat = row[name]
        assert lat["n"] == 100 and lat["batch_size"] == 1 and 0 < lat["median_ms"] <= lat["p95_ms"]
    assert row["machine"] == m.hardware() and row["threads"] >= 1
    assert "bge-small" in row["reference_model"]
    assert row["latency"]["median_ms"] > row["reference_latency"]["median_ms"]    # 596M against 33M parameters


def test_real_features_file_is_in_the_manifest_with_its_size_and_hash(real):
    row = real["comparison_rows"][KEY]
    f = ec.FEATURES_PATH
    assert row["features"]["file"] == "release/hf/sources/qwen3_embedding_features.npz"
    assert row["features"]["sha256"] == hashlib.sha256(f.read_bytes()).hexdigest()
    listed = (SOURCES / "MANIFEST.md").read_text()
    assert f"`{f.name}` | {f.stat().st_size} | `{row['features']['sha256']}`" in listed


def test_real_run_left_the_bge_headline_and_the_other_keys_as_they_were(real):
    assert real["test"]["k"] == 194 and real["test"]["accuracy"] == 0.97
    for key in ("cv", "baselines", "head", "calibration_quality", "bootstrap"):
        assert key in real
