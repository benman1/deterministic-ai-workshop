"""Task 1.3 of docs/hf_release_plan.md: grouped 5-fold cross-validation for the bge-small head.

Three groups. (1) The building blocks of release/hf/cv_router.py on small synthetic data (no
model download). (2) The command line, run on the real stored features against a temporary copy
of results.json. (3) The diagnostic from the plan: the real release/hf/bge/results.json gains a
`cv` entry. Groups 1 and 2 fail at import until the script exists; group 3 fails until it has run.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "release" / "hf"))
import cv_router as cv  # noqa: E402

BGE = HERE / "release" / "hf" / "bge"
SOURCES = HERE / "release" / "hf" / "sources"
SCRIPT = HERE / "release" / "hf" / "cv_router.py"
ROUTES = cv.ROUTES


# ---- synthetic data ---------------------------------------------------------------------------

def synthetic(dim=16, seed=1, noise=0.15, scenarios=12):
    """8 routes x `scenarios` scenarios x 5 variants. Splits are irrelevant to cross-validation."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(8, dim))
    rows, feats = [], []
    for ri, route in enumerate(ROUTES):
        for si in range(scenarios):
            for v in range(5):
                rows.append({"label": route, "scenario": f"s{si:02d}", "variant": v + 1,
                             "text": f"{route} {si} {v}", "id": f"{route[:3]}-s{si:02d}-{v + 1}",
                             "split": "train"})
                feats.append(centres[ri] + rng.normal(scale=noise, size=dim))
    X = np.array(feats, dtype=np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return rows, X


def labels_groups(rows):
    y = np.array([ROUTES.index(r["label"]) for r in rows])
    g = np.array([f"{r['label']}:{r['scenario']}" for r in rows])
    return y, g


# ---- make_folds -------------------------------------------------------------------------------

def test_make_folds_keeps_every_scenario_in_one_fold():
    rows, _ = synthetic()
    y, g = labels_groups(rows)
    for train, test in cv.make_folds(y, g, 5, 0):
        assert set(g[train]).isdisjoint(set(g[test]))


def test_make_folds_tests_each_row_exactly_once():
    rows, _ = synthetic()
    y, g = labels_groups(rows)
    tests = np.concatenate([t for _, t in cv.make_folds(y, g, 5, 0)])
    assert sorted(tests.tolist()) == list(range(len(rows)))


def test_make_folds_gives_every_fold_every_route_in_train_and_test():
    rows, _ = synthetic()
    y, g = labels_groups(rows)
    folds = cv.make_folds(y, g, 5, 0)
    assert len(folds) == 5
    for train, test in folds:
        assert set(y[train]) == set(y[test]) == set(range(8))


def test_make_folds_is_deterministic_and_the_seed_changes_it():
    rows, _ = synthetic()
    y, g = labels_groups(rows)
    a, b, c = cv.make_folds(y, g, 5, 0), cv.make_folds(y, g, 5, 0), cv.make_folds(y, g, 5, 1)
    assert all(np.array_equal(x[1], z[1]) for x, z in zip(a, b))
    assert not all(np.array_equal(x[1], z[1]) for x, z in zip(a, c))


def test_make_folds_rejects_fewer_scenarios_than_folds_with_the_numbers():
    rows, _ = synthetic(scenarios=1)  # 8 groups
    y, g = labels_groups(rows)
    with pytest.raises(ValueError, match=r"8 scenarios.*9 folds|9 folds.*8 scenarios"):
        cv.make_folds(y, g, 9, 0)


def test_make_folds_rejects_a_label_group_mismatch():
    rows, _ = synthetic()
    y, g = labels_groups(rows)
    with pytest.raises(ValueError, match="same length"):
        cv.make_folds(y[:-1], g, 5, 0)


# ---- run_cv -----------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def synth_cv():
    rows, X = synthetic()
    return rows, X, cv.run_cv(rows, X, n_folds=5, seed=0)


def test_run_cv_on_separable_data_is_near_perfect_with_one_row_per_fold(synth_cv):
    rows, X, out = synth_cv
    assert len(out["per_fold"]) == 5
    assert out["accuracy"]["mean"] > 0.97 and out["macro_f1"]["mean"] > 0.97
    assert sum(f["n"] for f in out["per_fold"]) == len(rows)
    assert all(f["C"] in cv.C_GRID for f in out["per_fold"])


def test_run_cv_summary_matches_the_fold_rows(synth_cv):
    _, _, out = synth_cv
    accs = [f["accuracy"] for f in out["per_fold"]]
    assert out["accuracy"]["mean"] == pytest.approx(np.mean(accs))
    assert out["accuracy"]["min"] == min(accs) and out["accuracy"]["max"] == max(accs)
    assert out["accuracy"]["sd"] == pytest.approx(np.std(accs, ddof=1))
    f1s = [f["macro_f1"] for f in out["per_fold"]]
    assert out["macro_f1"]["mean"] == pytest.approx(np.mean(f1s))
    assert out["pooled"]["k"] == sum(f["k"] for f in out["per_fold"])
    assert out["pooled"]["n"] == sum(f["n"] for f in out["per_fold"])
    lo, hi = out["pooled"]["wilson"]
    assert 0 <= lo <= out["pooled"]["accuracy"] <= hi <= 1
    lo, hi = out["pooled"]["cluster_ci"]
    assert 0 <= lo <= hi <= 1


def test_run_cv_chooses_c_without_looking_at_the_held_out_fold(synth_cv):
    """Wreck the held-out rows' features: the C chosen for that fold and its calibration count
    must not move, because neither may depend on rows the fold is tested on."""
    rows, X, base = synth_cv
    y, g = labels_groups(rows)
    for fold in (0, 3):
        test_idx = cv.make_folds(y, g, 5, 0)[fold][1]
        X2 = X.copy()
        X2[test_idx] = np.random.default_rng(9).normal(size=(len(test_idx), X.shape[1])).astype(np.float32)
        again = cv.run_cv(rows, X2, n_folds=5, seed=0)
        for key in ("C", "inner_train_n", "inner_calibration_n", "inner_calibration_correct"):
            assert again["per_fold"][fold][key] == base["per_fold"][fold][key], (fold, key)
        assert again["per_fold"][fold]["accuracy"] < base["per_fold"][fold]["accuracy"]


def test_run_cv_never_trains_on_a_held_out_scenario():
    """The inner split is carved from the outer training rows only and by scenario."""
    rows, _ = synthetic()
    y, g = labels_groups(rows)
    for train, test in cv.make_folds(y, g, 5, 0):
        itr, ical = cv.inner_split(y[train], g[train], seed=0)
        assert set(g[train][itr]).isdisjoint(set(g[train][ical]))
        assert set(g[train][itr]).isdisjoint(set(g[test]))
        assert set(g[train][ical]).isdisjoint(set(g[test]))
        assert len(itr) + len(ical) == len(train)


def test_run_cv_logs_one_flushed_line_per_fold():
    rows, X = synthetic()
    lines = []
    cv.run_cv(rows, X, n_folds=5, seed=0, log=lines.append)
    assert len(lines) == 5
    assert all(l.startswith(f"fold {i + 1}/5") for i, l in enumerate(lines))


def test_run_cv_rejects_nan_features():
    rows, X = synthetic()
    X[3, 2] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        cv.run_cv(rows, X)


def test_run_cv_rejects_a_feature_row_count_that_differs_from_the_messages():
    rows, X = synthetic()
    with pytest.raises(ValueError, match=r"features have 479 rows but there are 480 messages"):
        cv.run_cv(rows, X[:-1])


def test_run_cv_rejects_empty_rows_and_unknown_routes():
    with pytest.raises(ValueError, match="no rows"):
        cv.run_cv([], np.zeros((0, 4), dtype=np.float32))
    rows, X = synthetic()
    rows[0] = {**rows[0], "label": "not_a_route"}
    with pytest.raises(ValueError, match="not_a_route"):
        cv.run_cv(rows, X)


# ---- the 3-point rule -------------------------------------------------------------------------

@pytest.mark.parametrize("single, cv_mean, figure", [
    (0.970, 0.9349, "cv"),            # 3.51 points below: the card headline is the CV figure
    (0.970, 0.9400, "single_split"),  # exactly 3 points (0.97 - 0.94 is 0.03000000000000003 in floats)
    (0.970, 0.9450, "single_split"),
    (0.970, 0.9800, "single_split"),  # CV above the single split
    (0.970, 0.9700, "single_split"),
])
def test_headline_rule_is_strictly_more_than_three_points(single, cv_mean, figure):
    h = cv.headline(cv_mean, single)
    assert h["figure"] == figure
    assert h["difference_points"] == pytest.approx((cv_mean - single) * 100)
    assert "3" in h["rule"]


# ---- writing into results.json ----------------------------------------------------------------

def test_add_cv_keeps_the_other_keys_and_a_rerun_replaces_cv(tmp_path):
    p = tmp_path / "results.json"
    p.write_text(json.dumps({"test": {"k": 194}, "cv": {"old": True}}))
    cv.add_cv(p, {"folds": 5})
    assert json.loads(p.read_text()) == {"test": {"k": 194}, "cv": {"folds": 5}}
    cv.add_cv(p, {"folds": 5})
    assert json.loads(p.read_text()) == {"test": {"k": 194}, "cv": {"folds": 5}}
    assert [q.name for q in tmp_path.iterdir()] == ["results.json"]  # no temp file left behind


def test_add_cv_refuses_a_missing_or_broken_results_file_and_leaves_it_alone(tmp_path):
    with pytest.raises(FileNotFoundError, match="results.json"):
        cv.add_cv(tmp_path / "results.json", {"folds": 5})
    p = tmp_path / "results.json"
    p.write_text("{not json")
    with pytest.raises(ValueError, match="results.json"):
        cv.add_cv(p, {"folds": 5})
    assert p.read_text() == "{not json"


# ---- load_features ----------------------------------------------------------------------------

def _write_features(path, rows, X, ids=None):
    np.savez(path, ids=np.array(ids if ids is not None else [r["id"] for r in rows]), embeddings=X)


def test_load_features_returns_the_matrix_when_ids_match(tmp_path):
    rows, X = synthetic()
    _write_features(tmp_path / "f.npz", rows, X)
    np.testing.assert_array_equal(cv.load_features(tmp_path / "f.npz", rows), X)


def test_load_features_names_the_first_id_that_differs(tmp_path):
    rows, X = synthetic()
    ids = [r["id"] for r in rows]
    ids[7], ids[8] = ids[8], ids[7]
    _write_features(tmp_path / "f.npz", rows, X, ids)
    with pytest.raises(ValueError, match=f"row 7.*{ids[7]}"):
        cv.load_features(tmp_path / "f.npz", rows)


def test_load_features_rejects_a_missing_file_and_a_row_count_mismatch(tmp_path):
    rows, X = synthetic()
    with pytest.raises(FileNotFoundError, match="nope.npz"):
        cv.load_features(tmp_path / "nope.npz", rows)
    _write_features(tmp_path / "f.npz", rows[:-1], X[:-1])
    with pytest.raises(ValueError, match="479"):
        cv.load_features(tmp_path / "f.npz", rows)


# ---- the command line, on the real stored features --------------------------------------------

def _run(tmp_path, *extra, results=True):
    work = tmp_path / "work"
    if not work.exists():
        shutil.copytree(SOURCES, work / "sources")
        shutil.copy(BGE / "features.npz", work / "features.npz")
        if results:
            shutil.copy(BGE / "results.json", work / "results.json")
    args = [sys.executable, "-I", str(SCRIPT), "--rows", str(work / "sources" / "meridian_triage.jsonl"),
            "--manifest", str(work / "sources" / "MANIFEST.md"), "--features", str(work / "features.npz"),
            "--results", str(work / "results.json"), *extra]
    return subprocess.run(args, capture_output=True, text=True, cwd=tmp_path), work


def test_cli_writes_cv_with_one_line_per_fold_and_leaves_the_rest_of_results_alone(tmp_path):
    before = json.loads((BGE / "results.json").read_text())
    before.pop("cv", None)
    p, work = _run(tmp_path)
    assert p.returncode == 0, p.stderr
    fold_lines = [l for l in p.stdout.splitlines() if l.startswith("fold ")]
    assert len(fold_lines) == 5
    after = json.loads((work / "results.json").read_text())
    assert len(after["cv"]["per_fold"]) == 5
    assert {k: v for k, v in after.items() if k != "cv"} == before
    first = (work / "results.json").read_bytes()
    p2, _ = _run(tmp_path)
    assert p2.returncode == 0 and (work / "results.json").read_bytes() == first  # a rerun is byte-identical


def test_cli_refuses_tampered_data_and_leaves_results_untouched(tmp_path):
    p, work = _run(tmp_path, results=True)  # first call only builds the copy; we then break it
    (work / "results.json").write_bytes((BGE / "results.json").read_bytes())
    f = work / "sources" / "meridian_triage.jsonl"
    f.write_bytes(f.read_bytes() + b"\n")
    keep = (work / "results.json").read_bytes()
    p, _ = _run(tmp_path)
    assert p.returncode == 1
    assert "meridian_triage.jsonl" in p.stderr and "hash" in p.stderr
    assert (work / "results.json").read_bytes() == keep


def test_cli_refuses_a_results_file_written_for_other_data_and_leaves_it_alone(tmp_path):
    p, work = _run(tmp_path)
    res = json.loads((BGE / "results.json").read_text())
    res["data"]["sha256"] = "0" * 64
    (work / "results.json").write_text(json.dumps(res))
    keep = (work / "results.json").read_bytes()
    p, _ = _run(tmp_path)
    assert p.returncode == 1 and "different data" in p.stderr
    assert (work / "results.json").read_bytes() == keep


def test_cli_exits_with_a_clear_message_when_results_json_is_missing(tmp_path):
    p, work = _run(tmp_path, results=False)
    assert p.returncode == 1
    assert "results.json" in p.stderr and "train_router.py" in p.stderr
    assert not (work / "results.json").exists()


def test_cli_exits_with_a_clear_message_when_the_features_are_for_other_rows(tmp_path):
    p, work = _run(tmp_path)
    z = np.load(work / "features.npz")
    ids = z["ids"].copy()
    ids[[0, 1]] = ids[[1, 0]]
    np.savez(work / "features.npz", ids=ids, embeddings=z["embeddings"])
    (work / "results.json").write_bytes((BGE / "results.json").read_bytes())
    keep = (work / "results.json").read_bytes()
    p, _ = _run(tmp_path)
    assert p.returncode == 1 and "row 0" in p.stderr
    assert (work / "results.json").read_bytes() == keep


# ---- the diagnostic from the plan: the real run ----------------------------------------------

@pytest.fixture(scope="module")
def real():
    path = BGE / "results.json"
    assert path.exists(), f"{path} does not exist: run release/hf/train_router.py"
    data = json.loads(path.read_text())
    assert "cv" in data, "results.json has no `cv`: run release/hf/cv_router.py"
    return data


def test_real_cv_has_five_folds_of_scenario_groups_covering_all_1200_messages(real):
    c = real["cv"]
    assert c["n_folds"] == 5 and len(c["per_fold"]) == 5
    assert c["grouping"].startswith("route:scenario") and c["n_groups"] == 240
    assert sum(f["n"] for f in c["per_fold"]) == c["pooled"]["n"] == 1200
    assert all(f["n_groups"] == 48 for f in c["per_fold"])


def test_real_cv_summary_agrees_with_its_folds_and_is_plausible(real):
    c = real["cv"]
    accs = [f["accuracy"] for f in c["per_fold"]]
    assert c["accuracy"]["mean"] == pytest.approx(np.mean(accs))
    assert c["accuracy"]["min"] == pytest.approx(min(accs)) and c["accuracy"]["max"] == pytest.approx(max(accs))
    assert c["macro_f1"]["mean"] == pytest.approx(np.mean([f["macro_f1"] for f in c["per_fold"]]))
    assert c["pooled"]["k"] == sum(f["k"] for f in c["per_fold"])
    assert 0.85 <= c["accuracy"]["mean"] <= 1.0  # sanity bound only: a head this far off is a bug
    assert all(f["C"] in (0.1, 1, 10, 100) for f in c["per_fold"])


def test_real_cv_headline_follows_the_three_point_rule(real):
    c = real["cv"]
    single = real["test"]["accuracy"]
    assert c["single_split"]["accuracy"] == single and c["single_split"]["k"] == real["test"]["k"]
    drop = round((single - c["accuracy"]["mean"]) * 100, 9)
    assert c["headline"]["figure"] == ("cv" if drop > 3 else "single_split")
    assert c["headline"]["difference_points"] == pytest.approx((c["accuracy"]["mean"] - single) * 100)
