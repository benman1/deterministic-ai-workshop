"""Task 1.7 of docs/hf_release_plan.md: fit and score the frozen-Qwen3.5 head by the procedure in
release/hf/qwen/PROTOCOL.md. Fails at import until release/hf/qwen/fit_head.py exists.

Groups: (1) the building blocks on small synthetic data (no Qwen weights, no network); (2) the command
line on the real stored features, writing to a temporary folder; (3) the real run, which fails until
release/hf/qwen/results.json exists and which checks every number in it against the files it came from.
"""
import hashlib
import json
import re
import shutil
import sys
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

import baselines  # noqa: E402
import cv_router  # noqa: E402
import fit_head as fh  # noqa: E402
import meridian as m  # noqa: E402
import train_router as tr  # noqa: E402
import verify_sources  # noqa: E402

ROUTES = m.ROUTES
ROWS_PATH = SOURCES / "meridian_triage.jsonl"
MANIFEST = SOURCES / "MANIFEST.md"
FEATURES = SOURCES / "qwen_features.npz"
PROTOCOL = QWEN / "PROTOCOL.md"
RESULTS = QWEN / "results.json"
HEAD = QWEN / "head.safetensors"
PREDICTIONS = QWEN / "test_predictions.json"
BGE_RESULTS = HF / "bge" / "results.json"


# ---- synthetic data ---------------------------------------------------------------------------

def synthetic(dim=24, seed=3, noise=1.0):
    """8 routes x 30 scenarios x 5 variants, split 20/5/5 scenarios per route (800/200/200 messages).
    Column 0 is loud (like the large-activation columns of a decoder) and every column has a non-zero mean."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(8, dim)) * 1.5
    rows, feats = [], []
    for ri, route in enumerate(ROUTES):
        for si in range(30):
            split = "train" if si < 20 else "calibration" if si < 25 else "test"
            for v in range(5):
                rows.append({"id": f"{route[:3]}-s{si:02d}-{v + 1}", "label": route, "scenario": f"s{si:02d}",
                             "variant": v + 1, "text": f"{route} {si} {v}", "split": split})
                feats.append(centres[ri] + rng.normal(scale=noise, size=dim))
    X = np.array(feats, dtype=np.float32)
    X[:, 0] *= 50.0
    X += 3.0
    return rows, X


def labels(rows):
    return np.array([m.ROUTE_ID[r["label"]] for r in rows])


def splits(rows):
    s = np.array([r["split"] for r in rows])
    return s == "train", s == "calibration", s == "test"


# ---- the scale --------------------------------------------------------------------------------

def test_sigma_is_the_training_std_and_no_mean_is_subtracted():
    rng = np.random.default_rng(0)
    X = rng.normal(loc=5.0, scale=[1.0, 2.0, 4.0], size=(400, 3)).astype(np.float32)
    sigma = fh.fit_sigma(X)
    assert sigma == pytest.approx(X.astype(np.float64).std(axis=0))
    scaled = fh.apply_scale(X, sigma)
    assert scaled.mean(axis=0) == pytest.approx(X.mean(axis=0) / sigma)  # the mean is still there
    assert abs(scaled.mean(axis=0)).min() > 1.0
    assert scaled.dtype == np.float64


def test_a_constant_training_column_is_refused_with_a_count():
    X = np.ones((10, 4), dtype=np.float32)
    X[:, 1] = np.arange(10)
    with pytest.raises(ValueError, match="3 feature columns"):
        fh.fit_sigma(X)


# ---- the C search -----------------------------------------------------------------------------

def fake_eval(scores):
    """fit_eval for search_c: calibration messages right per exponent of ten (200 calibration messages)."""
    def fit_eval(C):
        e = round(np.log10(C))
        return scores[e], 200, f"model@{C}", {}
    return fit_eval


def test_search_keeps_an_interior_winner_without_expanding():
    scores = {-3: 100, -2: 150, -1: 180, 0: 170, 1: 120}
    C, table, model, info = fh.search_c(fake_eval(scores))
    assert C == 0.1 and model == "model@0.1"
    assert [r["C"] for r in table] == [0.001, 0.01, 0.1, 1.0, 10.0]
    assert [r["calibration_correct"] for r in table] == [100, 150, 180, 170, 120]
    assert all(r["calibration_n"] == 200 for r in table)
    assert info["expansions"] == [] and info["winner_on_edge"] is False
    assert info["start_grid"] == info["final_grid"] == [0.001, 0.01, 0.1, 1.0, 10.0]


def test_a_tie_goes_to_the_smaller_c():
    scores = {-3: 100, -2: 180, -1: 180, 0: 180, 1: 100}
    C, _, _, _ = fh.search_c(fake_eval(scores))
    assert C == 0.01


def test_a_winner_at_the_top_grows_the_grid_by_one_decade_and_repeats_up_to_twice():
    scores = {e: 100 + 10 * e for e in range(-3, 6)}  # better with every decade
    C, table, _, info = fh.search_c(fake_eval(scores))
    assert C == 1000.0, "two expansions: 100 and 1000, then stop"
    assert [r["C"] for r in table] == [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
    assert info["expansions"] == ["up", "up"]
    assert info["winner_on_edge"] is True, "the rule stops at two expansions and says the winner is still on the edge"
    assert info["final_grid"][-1] == 1000.0


def test_a_winner_at_the_bottom_grows_the_grid_downwards():
    scores = {e: 100 - 10 * e for e in range(-6, 2)}
    C, table, _, info = fh.search_c(fake_eval(scores))
    assert C == 1e-5
    assert [r["C"] for r in table][0] == 1e-5 and len(table) == 7
    assert info["expansions"] == ["down", "down"]


def test_expansion_stops_when_the_winner_moves_inside_the_grid():
    scores = {-3: 0, -2: 0, -1: 0, 0: 10, 1: 30, 2: 40, 3: 20}
    C, table, _, info = fh.search_c(fake_eval(scores))
    assert C == 100.0
    assert info["expansions"] == ["up", "up"] and info["winner_on_edge"] is False
    assert [r["C"] for r in table][-1] == 1000.0


def test_no_expansion_when_zero_expansions_are_allowed():
    scores = {e: 100 + 10 * e for e in range(-3, 6)}
    C, table, _, info = fh.search_c(fake_eval(scores), max_expansions=0)
    assert C == 10.0 and len(table) == 5 and info["expansions"] == [] and info["winner_on_edge"] is True


def test_grid_values_are_the_exact_decimals():
    _, table, _, _ = fh.search_c(fake_eval({-3: 1, -2: 2, -1: 3, 0: 2, 1: 1}))
    assert [r["C"] for r in table] == [0.001, 0.01, 0.1, 1, 10]  # not 0.0010000000000000002
    _, table, _, _ = fh.search_c(fake_eval({e: -e for e in range(-6, 3)}))  # grows down by two decades
    assert [r["C"] for r in table] == [0.00001, 0.0001, 0.001, 0.01, 0.1, 1, 10]


def test_all_scores_tied_picks_the_smallest_c_and_grows_the_grid_down():
    """The protocol's two rules together: the smaller C wins a tie, and a winner on the smallest C grows the grid."""
    C, table, _, info = fh.search_c(fake_eval({e: 7 for e in range(-6, 3)}))
    assert C == 1e-5 and info["expansions"] == ["down", "down"] and info["winner_on_edge"] is True


# ---- the head ---------------------------------------------------------------------------------

def test_primary_head_has_no_intercept_and_folds_into_a_bias_free_score_weight():
    rows, X = synthetic()
    y = labels(rows)
    t, c, _ = splits(rows)
    C, table, fitted = fh.choose_head(X[t], y[t], X[c], y[c])
    assert fitted.clf.fit_intercept is False
    assert np.all(fitted.clf.intercept_ == 0)
    W = fitted.score_weight()
    assert W.shape == (8, X.shape[1])
    assert X.astype(np.float64) @ W.T == pytest.approx(fitted.decision_function(X), rel=1e-9, abs=1e-9)
    assert fitted.predict(X).tolist() == (X.astype(np.float64) @ W.T).argmax(1).tolist()


def test_centred_head_carries_a_mean_and_an_intercept_and_cannot_be_packaged():
    rows, X = synthetic()
    y = labels(rows)
    t, c, _ = splits(rows)
    _, _, fitted = fh.choose_head(X[t], y[t], X[c], y[c], centred=True)
    assert fitted.clf.fit_intercept is True
    assert fitted.mu is not None and fitted.mu == pytest.approx(X[t].astype(np.float64).mean(axis=0))
    with pytest.raises(ValueError, match="bias"):
        fitted.score_weight()


def test_a_training_set_that_lacks_a_route_is_refused_and_names_it():
    rows, X = synthetic()
    y = labels(rows)
    t, c, _ = splits(rows)
    keep = t & (y != 3)
    with pytest.raises(ValueError, match="payment_dispute"):
        fh.choose_head(X[keep], y[keep], X[c], y[c])


def test_a_fit_that_does_not_converge_is_flagged_in_the_table():
    rows, X = synthetic()
    y = labels(rows)
    t, c, _ = splits(rows)
    _, table, _ = fh.choose_head(X[t], y[t], X[c], y[c], max_iter=1)
    assert table and all(r["converged"] is False for r in table)
    _, table, _ = fh.choose_head(X[t], y[t], X[c], y[c])
    assert all(r["converged"] is True and r["n_iter"] > 0 for r in table)


# ---- the prediction ---------------------------------------------------------------------------

def test_the_real_protocol_gives_one_prediction():
    p = fh.parse_prediction(PROTOCOL.read_text())
    assert (p["point"], p["low"], p["high"], p["n"]) == (182, 170, 192, 200)


@pytest.mark.parametrize("text", ["no prediction here", "Prediction: 182 of 200 right (91.0%), range 170 to 192 of 200 "
                                  "(85.0% to 96.0%)\nPrediction: 182 of 200 right (91.0%), range 170 to 192 of 200 "
                                  "(85.0% to 96.0%)"])
def test_parse_prediction_wants_exactly_one_line(text):
    with pytest.raises(ValueError, match="exactly one"):
        fh.parse_prediction(text)


@pytest.mark.parametrize("k,held", [(0, False), (169, False), (170, True), (182, True), (192, True), (193, False), (200, False)])
def test_the_prediction_holds_inside_the_range_ends_included(k, held):
    assert fh.judge_prediction(k, 182, 170, 192)["held"] is held


@pytest.mark.parametrize("k,words", [
    (185, ["185 of 200", "3 above", "182", "inside the range 170 to 192", "held"]),
    (182, ["equals the point prediction of 182", "held"]),
    (175, ["7 below", "inside the range"]),
    (193, ["1 above the top of the range 170 to 192", "did not hold"]),
    (160, ["10 below the bottom of the range 170 to 192", "did not hold"]),
])
def test_the_verdict_is_one_sentence_that_says_by_how_much(k, words):
    s = fh.judge_prediction(k, 182, 170, 192)["sentence"]
    assert s.endswith(".") and "\n" not in s and s.count(". ") == 0
    for w in words:
        assert w in s, (w, s)


# ---- fit and score on one split ---------------------------------------------------------------

def test_run_split_scores_the_documented_split_and_reports_every_number():
    rows, X = synthetic()
    res, fitted, z_test = fh.run_split(rows, X)
    assert res["head"]["train"]["n"] == 800 and res["head"]["calibration"]["n"] == 200
    t = res["test"]
    assert t["n"] == 200 and 0 <= t["k"] <= 200 and t["accuracy"] == t["k"] / 200
    assert t["wilson"] == [pytest.approx(v) for v in m.wilson(t["k"], 200)]
    assert t["cluster_ci"][0] <= t["accuracy"] <= t["cluster_ci"][1]
    cm = np.array(t["confusion_matrix"])
    assert cm.shape == (8, 8) and cm.sum() == 200 and np.trace(cm) == t["k"]
    assert t["weakest_route"]["route"] in ROUTES
    q = res["calibration_quality"]
    assert q["before"]["nll"] > 0 and q["after"]["nll"] > 0
    assert res["head"]["fit_intercept"] is False and res["head"]["max_iter"] == 5000
    assert res["head"]["temperature"] > 0
    assert z_test.shape == (200, 8)
    assert res["test_pred"] == [ROUTES[i] for i in z_test.argmax(1)]


def test_test_messages_never_influence_c_the_temperature_or_the_head():
    rows, X = synthetic()
    a, fa, _ = fh.run_split(rows, X)
    rows2, X2 = [dict(r) for r in rows], X.copy()
    _, _, te = splits(rows)
    rng = np.random.default_rng(9)
    X2[te] = rng.normal(size=(te.sum(), X.shape[1])) * 100
    for r, is_test in zip(rows2, te):
        if is_test:
            r["label"] = ROUTES[(m.ROUTE_ID[r["label"]] + 1) % 8]
    b, fb, _ = fh.run_split(rows2, X2)
    assert a["head"] == b["head"]
    assert np.array_equal(fa.clf.coef_, fb.clf.coef_)
    assert a["test"] != b["test"], "the test score itself must change when the test rows change"


def test_run_split_is_deterministic():
    rows, X = synthetic()
    a, _, _ = fh.run_split(rows, X)
    b, _, _ = fh.run_split(rows, X)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_run_split_refuses_nan_wrong_row_count_and_wrong_splits():
    rows, X = synthetic()
    bad = X.copy()
    bad[5, 5] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        fh.run_split(rows, bad)
    with pytest.raises(ValueError, match="1199 rows"):
        fh.run_split(rows, X[:-1])
    with pytest.raises(ValueError, match="rows, expected"):
        fh.run_split([dict(r, split="train") if r["split"] == "calibration" and i % 7 == 0 else r
                      for i, r in enumerate(rows)], X)


# ---- the comparison rows ----------------------------------------------------------------------

def test_comparison_rows_are_labelled_unpackaged_and_use_their_own_features():
    rows, X = synthetic()
    rng = np.random.default_rng(4)
    noise = rng.normal(size=X.shape).astype(np.float32) * 3 + 3  # the "mean" features carry no signal here
    got = fh.comparison_rows(rows, X, noise)
    assert set(got) == {"mean_pooled", "last_centred_intercept"}
    for row in got.values():
        assert row["packaged"] is False and row["can_change_headline"] is False
        assert row["test"]["n"] == 200 and row["description"]
    assert got["mean_pooled"]["features"] == "mean" and got["mean_pooled"]["fit_intercept"] is False
    assert got["last_centred_intercept"]["features"] == "last"
    assert got["last_centred_intercept"]["fit_intercept"] is True and got["last_centred_intercept"]["centred"] is True
    assert got["mean_pooled"]["test"]["accuracy"] < 0.4, "noise features must score near chance (12.5%)"
    assert got["last_centred_intercept"]["test"]["accuracy"] > 0.8
    for row in got.values():  # the post hoc cross-validation of each row, on the folds of task 1.3
        cv = row["cv"]
        assert cv["post_hoc"] is True and "post hoc" in cv["note"] and cv["n_folds"] == 5
        assert cv["pooled"]["n"] == 1200 and sum(cv["per_fold_n"]) == 1200 and sum(cv["per_fold_k"]) == cv["pooled"]["k"]
    assert got["mean_pooled"]["cv"]["pooled"]["accuracy"] < 0.4 < 0.8 < got["last_centred_intercept"]["cv"]["pooled"]["accuracy"]


# ---- cross-validation -------------------------------------------------------------------------

def test_run_cv_hook_never_shows_the_fit_a_held_out_row():
    rows, _ = synthetic()
    X = np.zeros((len(rows), 2), dtype=np.float32)
    X[:, 0] = np.arange(len(rows))  # the first column names the row
    y = labels(rows)
    seen = []

    class Predictor:
        def __init__(self, tr_idx, ca_idx):
            self.tr_idx, self.ca_idx = tr_idx, ca_idx

        def predict(self, Xh):
            seen.append((set(self.tr_idx), set(self.ca_idx), set(Xh[:, 0].astype(int))))
            return np.zeros(len(Xh), dtype=int)

    def fit(X_tr, y_tr, X_ca, y_ca):
        return 1, [{"C": 1, "calibration_correct": 0, "calibration_n": len(y_ca)}], \
            Predictor(X_tr[:, 0].astype(int), X_ca[:, 0].astype(int))

    out = cv_router.run_cv(rows, X, fit=fit)
    assert len(seen) == 5 and out["n_folds"] == 5
    for tr_idx, ca_idx, held in seen:
        assert not (held & tr_idx) and not (held & ca_idx) and not (tr_idx & ca_idx)
    assert sorted(set().union(*[h for _, _, h in seen])) == list(range(len(rows)))
    assert y.shape[0] == 1200


def test_run_cv_without_a_hook_is_unchanged():
    rows, X = synthetic(dim=16)
    a = cv_router.run_cv(rows, X)
    b = cv_router.run_cv(rows, X, fit=tr.choose_c)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_cross_validate_with_the_centred_recipe_fits_an_intercept_inside_each_fold():
    rows, X = synthetic()
    cv = fh.cross_validate(rows, X, centred=True)
    assert "intercept is fitted" in cv["procedure"] and "no intercept" not in cv["procedure"]


def test_cross_validate_uses_the_scaled_no_intercept_head_inside_each_fold():
    rows, X = synthetic()
    cv = fh.cross_validate(rows, X)
    assert cv["n_folds"] == 5 and [f["n"] for f in cv["per_fold"]] == [240] * 5
    assert cv["pooled"]["n"] == 1200 and "scale" in cv["procedure"] and "intercept" in cv["procedure"]
    assert cv["c_grid"] == [0.001, 0.01, 0.1, 1.0, 10.0]
    assert cv["pooled"]["wilson"][0] <= cv["pooled"]["accuracy"] <= cv["pooled"]["wilson"][1]
    assert cv["accuracy"]["min"] <= cv["accuracy"]["mean"] <= cv["accuracy"]["max"]


# ---- the command line, on the real features, writing to a temporary folder --------------------

def run_main(tmp_path, capsys, **override):
    args = {"--rows": ROWS_PATH, "--manifest": MANIFEST, "--features": FEATURES, "--protocol": PROTOCOL,
            "--out": tmp_path / "out"}
    args.update({"--" + k: v for k, v in override.items()})
    argv = [x for kv in args.items() for x in (kv[0], str(kv[1]))]
    code = fh.main(argv)
    cap = capsys.readouterr()
    return code, cap.out, cap.err


def copy_sources(tmp_path):
    """A private copy of release/hf/sources, so a test can damage a file and the manifest still sits beside it."""
    dst = tmp_path / "sources"
    shutil.copytree(SOURCES, dst)
    return dst


def test_main_refuses_data_that_does_not_match_the_manifest_and_writes_nothing(tmp_path, capsys):
    src = copy_sources(tmp_path)
    (src / "meridian_triage.jsonl").write_bytes(ROWS_PATH.read_bytes() + b" ")
    code, out, err = run_main(tmp_path, capsys, rows=src / "meridian_triage.jsonl", manifest=src / "MANIFEST.md",
                              features=src / "qwen_features.npz")
    assert code == 1 and "does not match the manifest" in err and "meridian_triage.jsonl" in err
    assert not (tmp_path / "out").exists()


def test_main_refuses_features_whose_ids_are_in_another_order(tmp_path, capsys):
    src = copy_sources(tmp_path)
    z = np.load(FEATURES, allow_pickle=False)
    ids = z["ids"].copy()
    ids[[0, 1]] = ids[[1, 0]]
    bad = src / "qwen_features.npz"
    np.savez(bad, ids=ids, last=z["last"], mean=z["mean"])
    manifest = src / "MANIFEST.md"
    manifest.write_text(manifest.read_text()
                        .replace(hashlib.sha256(FEATURES.read_bytes()).hexdigest(), hashlib.sha256(bad.read_bytes()).hexdigest())
                        .replace(str(FEATURES.stat().st_size), str(bad.stat().st_size)))
    assert verify_sources.verify(manifest) == [], "the damaged copy must pass the manifest so the id check is what stops it"
    code, out, err = run_main(tmp_path, capsys, rows=src / "meridian_triage.jsonl", manifest=manifest, features=bad)
    assert code == 1 and "ids differ" in err
    assert not (tmp_path / "out").exists()


def test_main_reports_a_missing_features_file_with_its_path(tmp_path, capsys):
    code, out, err = run_main(tmp_path, capsys, features=tmp_path / "absent.npz")
    assert code == 1 and "absent.npz" in err and not (tmp_path / "out").exists()


def test_main_refuses_a_protocol_with_no_prediction(tmp_path, capsys):
    p = tmp_path / "PROTOCOL.md"
    p.write_text("# nothing here\n")
    code, out, err = run_main(tmp_path, capsys, protocol=p)
    assert code == 1 and "exactly one" in err and not (tmp_path / "out").exists()


def test_main_writes_results_head_and_predictions_for_the_real_features(tmp_path, capsys):
    code, out, err = run_main(tmp_path, capsys)
    assert code == 0, err
    got = tmp_path / "out"
    assert sorted(p.name for p in got.iterdir()) == ["head.safetensors", "results.json", "test_predictions.json"]
    res = json.loads((got / "results.json").read_text())
    assert res["test"]["n"] == 200 and res["cv"]["pooled"]["n"] == 1200
    assert "held" in out and f"{res['test']['k']}/200" in out
    assert out.count("\n") >= 8, "one flushed line per stage"


# ---- the real run (fails until release/hf/qwen/fit_head.py has been run) ----------------------

def _results():
    assert RESULTS.is_file(), f"{RESULTS} does not exist: task 1.7 has not run"
    return json.loads(RESULTS.read_text())


def _rows():
    return [json.loads(line) for line in ROWS_PATH.read_text().splitlines()]


def test_real_results_carry_counts_intervals_macro_f1_weakest_route_and_confusion_matrix():
    t = _results()["test"]
    assert t["n"] == 200 and isinstance(t["k"], int) and 0 <= t["k"] <= 200
    assert t["accuracy"] == pytest.approx(t["k"] / 200)
    assert t["wilson"] == pytest.approx(list(m.wilson(t["k"], 200)))
    lo, hi = t["cluster_ci"]
    assert 0 <= lo <= t["accuracy"] <= hi <= 1
    for key in ("macro_precision", "macro_recall", "macro_f1"):
        assert 0 <= t[key] <= 1
    assert t["weakest_route"]["route"] in ROUTES and t["weakest_route"]["rule"] == "lowest F1"
    cm = np.array(t["confusion_matrix"])
    assert cm.shape == (8, 8) and cm.sum() == 200 and np.trace(cm) == t["k"]
    assert t["route_order"] == ROUTES
    assert {r["support"] for r in t["per_route"].values()} == {25}


def test_real_results_follow_the_protocol_head_design():
    h = _results()["head"]
    assert h["fit_intercept"] is False and h["max_iter"] == 5000 and h["n_features"] == 1024
    assert "no mean" in h["scale"]
    table = h["c_search"]
    best = max(table, key=lambda r: (r["calibration_correct"], -r["C"]))
    assert h["C"] == best["C"], "the C with the most calibration messages right, the smaller C on a tie"
    assert {0.001, 0.01, 0.1, 1.0, 10.0} <= {r["C"] for r in table}
    assert len(h["c_expansions"]) <= 2
    assert h["train"]["n"] == 800 and h["calibration"]["n"] == 200
    assert 0 < h["temperature"] < 20
    assert all(r["converged"] for r in table) or h.get("convergence_note")
    q = _results()["calibration_quality"]
    assert q["before"]["nll"] > 0 and q["after"]["nll"] <= q["before"]["nll"] + 1e-9
    assert _results()["bootstrap"] == {"seed": 0, "n_boot": 5000, "unit": "route:scenario", "n_clusters": 40}


def test_real_prediction_is_compared_with_the_protocol_in_one_sentence():
    res = _results()
    p = fh.parse_prediction(PROTOCOL.read_text())
    pr = res["prediction"]
    assert (pr["point"], pr["low"], pr["high"]) == (p["point"], p["low"], p["high"])
    assert pr["k"] == res["test"]["k"]
    assert res["prediction_held"] is (p["low"] <= res["test"]["k"] <= p["high"]) is pr["held"]
    assert pr["sentence"] == fh.judge_prediction(res["test"]["k"], p["point"], p["low"], p["high"])["sentence"]


def test_real_results_name_their_inputs_by_hash():
    res = _results()
    entries = {r["file"]: r for r in verify_sources.parse_manifest(MANIFEST.read_text())}
    assert res["data"]["sha256"] == entries["meridian_triage.jsonl"]["sha256"]
    assert res["features"]["sha256"] == entries["qwen_features.npz"]["sha256"]
    assert res["model"]["revision"] == "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"


def test_real_saved_head_reproduces_the_stored_test_counts_and_predictions():
    from safetensors.numpy import load_file

    res = _results()
    arrays = load_file(str(HEAD))
    coef, sigma, temperature = arrays["coef"], arrays["sigma"], arrays["temperature"]
    assert coef.shape == (8, 1024) and sigma.shape == (1024,) and temperature.shape == (1,)
    assert temperature[0] == pytest.approx(res["head"]["temperature"], rel=1e-6)
    rows = _rows()
    with np.load(FEATURES, allow_pickle=False) as z:
        last = z["last"].astype(np.float64)
    test = np.array([r["split"] == "test" for r in rows])
    W = coef.astype(np.float64) / sigma.astype(np.float64)  # the score.weight task 2.1 will set
    pred = (last[test] @ W.T).argmax(1)
    y = labels([r for r in rows if r["split"] == "test"])
    assert int((pred == y).sum()) == res["test"]["k"]
    stored = json.loads(PREDICTIONS.read_text())
    assert [s["id"] for s in stored] == [r["id"] for r in rows if r["split"] == "test"]
    assert [s["pred"] for s in stored] == [ROUTES[i] for i in pred]


def test_real_cv_uses_the_same_folds_as_the_bge_cv_and_pools_all_1200():
    cv = _results()["cv"]
    bge = json.loads(BGE_RESULTS.read_text())["cv"]
    assert cv["n_folds"] == 5 and cv["pooled"]["n"] == 1200
    for a, b in zip(cv["per_fold"], bge["per_fold"]):
        assert (a["n"], a["n_groups"], a["inner_train_n"], a["inner_calibration_n"]) == \
               (b["n"], b["n_groups"], b["inner_train_n"], b["inner_calibration_n"])
    assert cv["pooled"]["k"] == sum(f["k"] for f in cv["per_fold"])
    assert cv["single_split"]["k"] == _results()["test"]["k"]
    assert cv["headline"]["figure"] in ("cv", "single_split")


FROM_FIT_HEAD = ("mean_pooled", "last_centred_intercept")   # task 1.10 adds more keys to comparison_rows later


def test_real_comparison_rows_are_labelled_and_cannot_change_the_headline():
    rows = {k: v for k, v in _results()["comparison_rows"].items() if k in FROM_FIT_HEAD}
    assert set(rows) == set(FROM_FIT_HEAD)
    for row in rows.values():
        assert row["packaged"] is False and row["can_change_headline"] is False
        assert row["test"]["n"] == 200 and row["head"]["C"] in {r["C"] for r in row["head"]["c_search"]}
    assert rows["last_centred_intercept"]["fit_intercept"] is True
    assert rows["mean_pooled"]["fit_intercept"] is False
    bge = json.loads(BGE_RESULTS.read_text())["cv"]
    for row in rows.values():
        cv = row["cv"]
        assert cv["post_hoc"] is True and cv["pooled"]["n"] == 1200 and cv["n_folds"] == 5
        assert cv["per_fold_n"] == [f["n"] for f in bge["per_fold"]], "the same folds as task 1.3"
        assert sum(cv["per_fold_k"]) == cv["pooled"]["k"]


def test_real_results_carry_the_baselines_table_and_it_checks():
    res = _results()
    assert "baselines" in res, "run release/hf/baselines.py --results release/hf/qwen/results.json"
    assert baselines.check_table(res["baselines"], SOURCES, _rows()) == []
    assert {r["id"] for r in res["baselines"]} >= {"bge_head_test", "kev_0.8b_test", "most_common_route_test"}


def test_real_results_carry_the_extraction_cost_from_the_log():
    c = _results()["cost"]
    assert c["extraction_seconds"] == 772.0 and c["messages"] == 1200
    assert c["seconds_per_message"] == pytest.approx(772.0 / 1200, abs=5e-4)
    assert c["dtype"] == "float32" and c["threads"] == 4 and c["source"] == "release/hf/qwen/extract.log"


ADDED_LATER = ("baselines", "quantization", "latency_ms", "mean_pooled_head")   # written by baselines.py (task 1.7), score_quantized.py (task 1.8), latency.py merge (task 2.7) and fit_mean_head.py (task 1.1 of docs/hf_meanpool_plan.md)
# decoder_comparison.py (task 1.10) adds keys inside comparison_rows; the comparison below keeps only the two of fit_head.py


def test_real_results_match_a_fresh_run_byte_for_byte_apart_from_the_keys_added_afterwards(tmp_path):
    shutil.copy(RESULTS, tmp_path / "before.json")
    out = tmp_path / "out"
    code = fh.main(["--out", str(out)])
    assert code == 0
    fresh = json.loads((out / "results.json").read_text())
    kept = {k: v for k, v in _results().items() if k not in ADDED_LATER}
    kept["comparison_rows"] = {k: v for k, v in kept["comparison_rows"].items() if k in FROM_FIT_HEAD}
    assert json.dumps(fresh, sort_keys=True) == json.dumps(kept, sort_keys=True)


def test_protocol_outcome_has_a_dated_task_1_7_section_with_the_count_and_the_verdict():
    text = PROTOCOL.read_text()
    heading = re.search(r"^### \d+ December 2026: task 1\.7.*$", text, re.M)
    assert heading, "no dated task 1.7 section under Outcome"
    section = text[heading.start():]
    res = _results()
    assert f"{res['test']['k']} of 200" in section
    assert "prediction_held" in section and "post hoc" in section
    assert text.index("task 1.6, features extracted") < heading.start()
    assert len(fh._PREDICTION.findall(text)) == 1, "the outcome must not add a second prediction line"


# ---- the figure -------------------------------------------------------------------------------

def test_figure_rows_carry_only_numbers_from_the_results_files():
    import plot_results as pr

    qwen, bge = _results(), json.loads(BGE_RESULTS.read_text())
    panels = pr.rows_for_panels(qwen, bge)
    by = {r["label"]: r for r in panels["test"]}
    assert by["Qwen3.5 last-token head"]["k"] == qwen["test"]["k"]
    assert by["Qwen3.5 mean-pooled"]["k"] == qwen["comparison_rows"]["mean_pooled"]["test"]["k"]
    assert by["bge-small head"]["k"] == bge["test"]["k"] and by["Kev-0.8B (tuned)"]["k"] == 185
    cv = {r["label"]: r for r in panels["cv"]}
    assert cv["Qwen3.5 last-token head"]["k"] == qwen["cv"]["pooled"]["k"]
    for rows in panels.values():
        assert [r["accuracy"] for r in rows] == sorted((r["accuracy"] for r in rows), reverse=True)
        for r in rows:
            assert r["low"] <= r["accuracy"] <= r["high"], r["label"]
            assert {"packaged", "comparison", "other"} >= {r["group"]}
    assert [r["group"] for r in panels["test"] + panels["cv"]].count("packaged") == 2


def test_figure_script_writes_a_png_and_refuses_results_without_baselines(tmp_path, capsys):
    import plot_results as pr

    out = tmp_path / "f.png"
    assert pr.main(["--out", str(out)]) == 0 and out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and out.stat().st_size > 20_000
    bare = tmp_path / "bare.json"
    bare.write_text(json.dumps({k: v for k, v in _results().items() if k != "baselines"}))
    assert pr.main(["--results", str(bare), "--out", str(tmp_path / "g.png")]) == 1
    assert "baselines" in capsys.readouterr().err and not (tmp_path / "g.png").exists()
    assert pr.main(["--results", str(tmp_path / "absent.json"), "--out", str(tmp_path / "h.png")]) == 1
