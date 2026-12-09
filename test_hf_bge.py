"""Task 1.2 of docs/hf_release_plan.md: train and save the bge-small head.

Two groups. The first group tests the building blocks of release/hf/train_router.py on small
synthetic data (no model download). The second group is the diagnostic from the plan: it reads
the real release/hf/bge/results.json and fails until the real run has written it.
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "release" / "hf"))
import train_router as tr  # noqa: E402

BGE = HERE / "release" / "hf" / "bge"
SOURCES = HERE / "release" / "hf" / "sources"
ROUTES = tr.ROUTES


# ---- synthetic data ---------------------------------------------------------------------------

def synthetic(dim=16, seed=1, noise=0.15):
    """8 routes; per route 4 train, 2 calibration and 2 test scenarios of 5 variants each."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(8, dim))
    rows, feats = [], []
    for ri, route in enumerate(ROUTES):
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


# ---- check_rows -------------------------------------------------------------------------------

def test_check_rows_accepts_well_formed_rows():
    rows, _ = synthetic()
    tr.check_rows(rows, expected=SMALL)


def test_check_rows_rejects_wrong_split_size_with_the_numbers():
    rows, _ = synthetic()
    with pytest.raises(ValueError, match=r"train has 159 rows, expected 160"):
        tr.check_rows(rows[1:], expected=SMALL)  # drops one training row


def test_check_rows_rejects_a_scenario_that_straddles_splits():
    rows, _ = synthetic()
    rows[0] = dict(rows[0], split="test")
    with pytest.raises(ValueError, match="straddles"):
        tr.check_rows(rows, expected={"train": 159, "calibration": 80, "test": 81})


def test_check_rows_rejects_an_unknown_route():
    rows, _ = synthetic()
    rows[3] = dict(rows[3], label="not_a_route")
    with pytest.raises(ValueError, match="not_a_route"):
        tr.check_rows(rows, expected=SMALL)


def test_check_rows_rejects_empty_input():
    with pytest.raises(ValueError, match="no rows"):
        tr.check_rows([], expected=SMALL)


# ---- load_rows and the manifest ---------------------------------------------------------------

def test_load_rows_reads_the_real_sources_copy():
    rows = tr.load_rows()
    assert len(rows) == 1200
    assert {r["split"] for r in rows} == {"train", "calibration", "test"}


def test_load_rows_refuses_data_that_no_longer_matches_the_manifest(tmp_path):
    dst = tmp_path / "sources"
    shutil.copytree(SOURCES, dst)
    f = dst / "meridian_triage.jsonl"
    f.write_bytes(f.read_bytes() + b"\n")
    with pytest.raises(RuntimeError, match="meridian_triage.jsonl.*hash|hash.*meridian_triage.jsonl"):
        tr.load_rows(dst / "meridian_triage.jsonl", dst / "MANIFEST.md")


def test_load_rows_with_a_missing_file_fails_with_its_path(tmp_path):
    with pytest.raises(FileNotFoundError, match="nowhere.jsonl"):
        tr.load_rows(tmp_path / "nowhere.jsonl", manifest=None)


# ---- the numbers ------------------------------------------------------------------------------

def test_ece_is_zero_for_perfectly_calibrated_confidence_and_large_for_a_confident_wrong_model():
    y = np.array([0, 1, 2, 3])
    perfect = np.eye(4)[y]  # confidence 1.0, accuracy 1.0
    assert tr.ece(perfect, y, bins=10) == pytest.approx(0.0)
    wrong = np.eye(4)[(y + 1) % 4]  # confidence 1.0, accuracy 0.0
    assert tr.ece(wrong, y, bins=10) == pytest.approx(1.0)


def test_ece_of_a_flat_correct_model_is_the_confidence_gap():
    y = np.array([0, 1, 0, 1])
    probs = np.array([[0.6, 0.4], [0.4, 0.6], [0.6, 0.4], [0.4, 0.6]])  # accuracy 1.0, confidence 0.6
    assert tr.ece(probs, y, bins=10) == pytest.approx(0.4)


def test_fit_temperature_softens_overconfident_logits_and_sharpens_flat_ones():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, size=400)
    base = rng.normal(size=(400, 4))
    base[np.arange(400), y] += 2.0  # informative but imperfect logits
    assert tr.fit_temperature(base * 8, y) > 2.0   # overconfident: T above 1
    assert tr.fit_temperature(base * 0.1, y) < 0.5  # flat: T below 1


def test_choose_c_takes_the_best_calibration_accuracy_and_the_smaller_c_on_a_tie():
    rows, X = synthetic()
    y = np.array([ROUTES.index(r["label"]) for r in rows])
    s = np.array([r["split"] for r in rows])
    C, table, clf = tr.choose_c(X[s == "train"], y[s == "train"], X[s == "calibration"], y[s == "calibration"])
    assert C in tr.C_GRID
    best = max(t["calibration_correct"] for t in table)
    assert [t for t in table if t["C"] == C][0]["calibration_correct"] == best
    tied = [t["C"] for t in table if t["calibration_correct"] == best]
    assert C == min(tied)
    assert [t["C"] for t in table] == list(tr.C_GRID)


def test_choose_c_with_a_single_class_fails_with_a_clear_error():
    X = np.random.default_rng(0).normal(size=(20, 4))
    with pytest.raises(ValueError, match="at least two classes"):
        tr.choose_c(X, np.zeros(20, dtype=int), X, np.zeros(20, dtype=int))


# ---- fit_and_score on synthetic data ------------------------------------------------------------

def test_fit_and_score_returns_every_field_the_card_needs():
    rows, X = synthetic()
    res, head = tr.fit_and_score(rows, X, expected=SMALL)
    t = res["test"]
    assert t["n"] == 80 and 0 <= t["k"] <= 80
    assert t["accuracy"] == pytest.approx(t["k"] / t["n"])
    assert len(t["wilson"]) == 2 and len(t["cluster_ci"]) == 2
    assert t["cluster_ci"][0] <= t["accuracy"] <= t["cluster_ci"][1]
    assert res["bootstrap"] == {"seed": 0, "n_boot": 5000, "unit": "route:scenario", "n_clusters": 16}
    for key in ("macro_precision", "macro_recall", "macro_f1"):
        assert 0.0 <= t[key] <= 1.0
    assert set(t["per_route"]) == set(ROUTES)
    assert t["weakest_route"]["route"] in ROUTES
    cm = np.array(t["confusion_matrix"])
    assert cm.shape == (8, 8) and cm.sum() == 80 and np.trace(cm) == t["k"]
    for phase in ("before", "after"):
        assert {"nll", "ece_10", "ece_15", "ece_30"} <= set(res["calibration_quality"][phase])
    assert res["calibration_quality"]["after"]["nll"] <= res["calibration_quality"]["before"]["nll"] + 1e-9
    assert head["coef"].shape == (8, X.shape[1]) and head["intercept"].shape == (8,)


def test_fit_and_score_does_not_change_when_called_twice():
    rows, X = synthetic()
    a, _ = tr.fit_and_score(rows, X, expected=SMALL)
    b, _ = tr.fit_and_score(rows, X, expected=SMALL)
    assert a == b


def test_fit_and_score_rejects_features_that_do_not_match_the_rows():
    rows, X = synthetic()
    with pytest.raises(ValueError, match=r"79\d?.*80\d|features.*rows"):
        tr.fit_and_score(rows, X[:-1], expected=SMALL)


def test_fit_and_score_rejects_nan_features():
    rows, X = synthetic()
    X[5, 3] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        tr.fit_and_score(rows, X, expected=SMALL)


# ---- head file: no pickle ---------------------------------------------------------------------

def test_head_round_trips_through_safetensors_without_pickle(tmp_path):
    rows, X = synthetic()
    _, head = tr.fit_and_score(rows, X, expected=SMALL)
    path = tmp_path / "head.safetensors"
    tr.save_head(path, head)
    back = tr.load_head(path)
    for k in ("coef", "intercept", "temperature"):
        np.testing.assert_array_equal(back[k], head[k])
    assert not path.read_bytes().startswith(b"\x80")  # a pickle stream starts with the PROTO opcode


def test_saved_head_logits_equal_the_sklearn_decision_function():
    rows, X = synthetic()
    s = np.array([r["split"] for r in rows])
    y = np.array([ROUTES.index(r["label"]) for r in rows])
    C, _, clf = tr.choose_c(X[s == "train"], y[s == "train"], X[s == "calibration"], y[s == "calibration"])
    _, head = tr.fit_and_score(rows, X, expected=SMALL)
    np.testing.assert_allclose(X[s == "test"] @ head["coef"].T + head["intercept"],
                               clf.decision_function(X[s == "test"]), atol=1e-5)


def test_the_release_code_and_outputs_use_no_pickle_or_joblib():
    src = (HERE / "release" / "hf" / "train_router.py").read_text()
    assert not re.search(r"^\s*(import|from)\s+(pickle|joblib|dill|cloudpickle)\b", src, re.M)
    assert "allow_pickle=True" not in src
    if BGE.exists():
        bad = [p.name for p in BGE.iterdir() if p.suffix in {".pkl", ".pickle", ".joblib", ".pt", ".bin"}]
        assert bad == []


def test_cli_refuses_tampered_data_and_writes_nothing(tmp_path):
    dst = tmp_path / "sources"
    shutil.copytree(SOURCES, dst)
    f = dst / "meridian_triage.jsonl"
    f.write_bytes(f.read_bytes() + b"\n")
    out = tmp_path / "out"
    p = subprocess.run([sys.executable, "-I", str(HERE / "release" / "hf" / "train_router.py"),
                        "--rows", str(f), "--manifest", str(dst / "MANIFEST.md"), "--out", str(out)],
                       capture_output=True, text=True, cwd=tmp_path)
    assert p.returncode != 0
    assert "meridian_triage.jsonl" in p.stderr and "hash" in p.stderr
    assert not out.exists()


# ---- the diagnostic from the plan: the real run ----------------------------------------------

@pytest.fixture(scope="module")
def real():
    path = BGE / "results.json"
    assert path.exists(), f"{path} does not exist: run release/hf/train_router.py"
    return json.loads(path.read_text())


def test_real_run_gets_193_to_195_of_200_right(real):
    t = real["test"]
    assert t["n"] == 200
    assert 193 <= t["k"] <= 195, t["k"]


def test_real_run_cluster_interval_is_where_the_notebook_put_it(real):
    lo, hi = real["test"]["cluster_ci"]
    assert 0.92 <= lo <= 0.94, lo
    assert 0.99 <= hi <= 1.00, hi


def test_real_run_records_what_it_was_run_on(real):
    assert real["model"] == {"repo": "BAAI/bge-small-en-v1.5",
                             "revision": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
                             "pooling": "cls", "normalized": True, "max_length": 256}
    assert real["data"]["sha256"] == "42c840012a8307c22d68acf1859865dfb2e4da9d12c29ecd37c138f1b822066b"
    assert real["data"]["split_sizes"] == {"train": 800, "calibration": 200, "test": 200}
    assert real["bootstrap"]["seed"] == 0 and real["bootstrap"]["n_clusters"] == 40
    assert real["head"]["C"] in (0.1, 1, 10, 100)
    assert [r["C"] for r in real["head"]["c_search"]] == [0.1, 1, 10, 100]
    assert real["head"]["temperature"] > 0


def test_real_run_confusion_matrix_and_per_route_rows_agree_with_the_count(real):
    t = real["test"]
    cm = np.array(t["confusion_matrix"])
    assert cm.shape == (8, 8) and cm.sum() == 200 and np.trace(cm) == t["k"]
    assert t["route_order"] == ROUTES
    for i, route in enumerate(ROUTES):
        row = t["per_route"][route]
        assert row["support"] == int(cm[i].sum()) == 25
        assert row["recall"] == pytest.approx(cm[i, i] / cm[i].sum())
    worst = min(t["per_route"], key=lambda r: t["per_route"][r]["f1"])
    assert t["weakest_route"]["route"] == worst


def test_real_run_head_files_reproduce_the_reported_count_without_sklearn(real):
    """Rebuild the test predictions from the stored features and head: the files are the model."""
    head = tr.load_head(BGE / "head.safetensors")
    z = np.load(BGE / "features.npz", allow_pickle=False)
    ids = list(z["ids"])
    rows = {r["id"]: r for r in tr.load_rows()}
    test_ids = [i for i in ids if rows[i]["split"] == "test"]
    X = z["embeddings"][[ids.index(i) for i in test_ids]]
    pred = (X @ head["coef"].T + head["intercept"]).argmax(1)
    y = np.array([ROUTES.index(rows[i]["label"]) for i in test_ids])
    assert int((pred == y).sum()) == real["test"]["k"]
    assert z["embeddings"].shape == (1200, 384) and not np.isnan(z["embeddings"]).any()
    stored = json.loads((BGE / "test_predictions.json").read_text())
    assert {p["id"]: p["pred"] for p in stored} == {i: ROUTES[k] for i, k in zip(test_ids, pred)}
    assert head["temperature"].shape == (1,) and float(head["temperature"][0]) == pytest.approx(real["head"]["temperature"])
