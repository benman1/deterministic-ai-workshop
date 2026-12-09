"""Fit and score the frozen Qwen3.5-0.8B-Base head for the Hugging Face release (task 1.7 of docs/hf_release_plan.md).

    .venv/bin/python release/hf/qwen/fit_head.py [--rows P] [--manifest P] [--features P] [--protocol P] [--out DIR]
    .venv/bin/python release/hf/baselines.py --results release/hf/qwen/results.json      # afterwards

The procedure is release/hf/qwen/PROTOCOL.md, design items 4 to 9, run on the features that task 1.6 saved
in release/hf/sources/qwen_features.npz (no Qwen weights are loaded, so any machine can run it):

  1. Check the data and the features against release/hf/sources/MANIFEST.md.
  2. Primary head. Each of the 1,024 `last` features is divided by its standard deviation over the 800
     training rows, with no mean subtracted, and LogisticRegression(fit_intercept=False, max_iter=5000) is
     fitted on them. Divided back, `coef / sigma` is exactly a `score.weight` of Qwen3_5ForSequenceClassification,
     which has no bias. C comes from {0.001, 0.01, 0.1, 1, 10} by the most calibration messages right (the smaller C
     on a tie); a winner on either end of the grid grows the grid by one decade that way, up to twice.
  3. One temperature, fitted on the 200 calibration messages. The 200 test messages are scored once.
  4. Grouped 5-fold cross-validation over all 1,200 messages with the folds of task 1.3
     (release/hf/cv_router.py), the scale, C and head fitted inside each fold.
  5. Two labelled comparison rows that are never packaged: the `mean` features with the same head, and the
     `last` features with a centred scale and a fitted intercept.
  6. Compare the test count with the pre-registered prediction in PROTOCOL.md (`prediction_held`).
  7. Write results.json, head.safetensors and test_predictions.json to --out.

results.json is written from nothing, so run release/hf/baselines.py after this script, never before.
No pickle or joblib is used: the head is three float arrays in a safetensors file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HF = HERE.parent
ROOT = HF.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HF))
sys.path.insert(0, str(HERE))

import cv_router  # noqa: E402  (run_cv, headline)
import extract_features as ef  # noqa: E402  (validate_features, HIDDEN, REPO, REVISION)
import meridian as m  # noqa: E402  (ROUTES, ROUTE_ID, cluster_ids)
import train_router as tr  # noqa: E402  (load_rows, check_rows, fit_temperature, _score, _quality)
import verify_sources  # noqa: E402  (sha256_of)

ROUTES = m.ROUTES
GRID_EXPONENTS = (-3, -2, -1, 0, 1)   # C = 0.001 ... 10
MAX_EXPANSIONS = 2
MAX_ITER = 5000
NUM_ROUTES = len(ROUTES)
SOURCES = HF / "sources"
ROWS_PATH = SOURCES / "meridian_triage.jsonl"
MANIFEST_PATH = SOURCES / "MANIFEST.md"
FEATURES_PATH = SOURCES / "qwen_features.npz"
PROTOCOL_PATH = HERE / "PROTOCOL.md"
LOG_PATH = HERE / "extract.log"
OUT_DIR = HERE

SCALE_ONLY = "each feature divided by its standard deviation over the training rows; no mean subtracted"
SCALE_CENTRED = "each feature has the training mean subtracted and is divided by its standard deviation over the training rows"
C_RULE = ("most calibration messages right; the smaller C on a tie; a winner on an end of the grid grows the grid "
          "by one decade that way, up to twice")


# ---- the scale -------------------------------------------------------------------------------

def fit_sigma(X) -> np.ndarray:
    """The standard deviation of each column over the training rows (float64, no mean removed from X)."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or len(X) < 2:
        raise ValueError(f"need a matrix of at least two training rows, got shape {X.shape}")
    sigma = X.std(axis=0)
    flat = int((~np.isfinite(sigma) | (sigma == 0)).sum())
    if flat:
        raise ValueError(f"{flat} feature column{'s are' if flat != 1 else ' is'} constant or not finite over the "
                         f"training rows, so {'they' if flat != 1 else 'it'} cannot be divided by the standard deviation")
    return sigma


def apply_scale(X, sigma: np.ndarray, mu: np.ndarray | None = None) -> np.ndarray:
    Z = np.asarray(X, dtype=np.float64)
    if mu is not None:
        Z = Z - mu
    return Z / sigma


# ---- the head --------------------------------------------------------------------------------

class Head:
    """A fitted logistic head with its scale. `search` holds how C was chosen; `temperature` is set by run_split."""

    def __init__(self, clf, sigma: np.ndarray, mu: np.ndarray | None = None):
        self.clf, self.sigma, self.mu, self.search, self.temperature = clf, sigma, mu, None, None

    def decision_function(self, X) -> np.ndarray:
        return self.clf.decision_function(apply_scale(X, self.sigma, self.mu))

    def predict(self, X) -> np.ndarray:
        return self.decision_function(X).argmax(axis=1)

    def score_weight(self) -> np.ndarray:
        """`coef / sigma`: the weight of a bias-free `score` layer that sees the raw `last` vector."""
        if self.mu is not None or self.clf.fit_intercept:
            raise ValueError("this head has a centring and a bias, and the score layer of "
                             "Qwen3_5ForSequenceClassification has no bias, so it cannot be packaged")
        return self.clf.coef_ / self.sigma


def _c(exponent: int) -> float:
    return float(f"1e{exponent}")  # 0.0001, not 0.00010000000000000002


def search_c(fit_eval, exponents=GRID_EXPONENTS, max_expansions: int = MAX_EXPANSIONS):
    """Choose C by calibration messages right. `fit_eval(C)` returns (k, n, model, extra dict).

    Returns (C, table, model, info). The smaller C wins a tie. A winner on the smallest or largest C grows the
    grid by one decade in that direction and the search repeats, at most `max_expansions` times in all."""
    lo, hi = min(exponents), max(exponents)
    start = [_c(e) for e in range(lo, hi + 1)]
    done: dict[int, tuple] = {}
    expansions: list[str] = []
    todo = list(range(lo, hi + 1))
    while True:
        for e in todo:
            done[e] = fit_eval(_c(e))
        best = min(done, key=lambda e: (-done[e][0], e))
        on_edge = best in (min(done), max(done))
        if not on_edge or len(expansions) >= max_expansions:
            break
        if best == min(done):
            todo = [min(done) - 1]
            expansions.append("down")
        else:
            todo = [max(done) + 1]
            expansions.append("up")
    table = [{"C": _c(e), "calibration_correct": done[e][0], "calibration_n": done[e][1], **done[e][3]}
             for e in sorted(done)]
    info = {"start_grid": start, "final_grid": [_c(e) for e in sorted(done)], "expansions": expansions,
            "winner_on_edge": bool(on_edge)}
    return _c(best), table, done[best][2], info


def choose_head(X_tr, y_tr, X_ca, y_ca, *, centred: bool = False, grid_exponents=GRID_EXPONENTS,
                max_expansions: int = MAX_EXPANSIONS, max_iter: int = MAX_ITER):
    """Fit the scale and the head on the training rows, choose C on the calibration rows.

    centred=False is the primary head (scale only, no intercept). centred=True is the comparison recipe
    (training mean subtracted, intercept fitted). Returns (C, table, Head) like train_router.choose_c."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression

    y_tr, y_ca = np.asarray(y_tr), np.asarray(y_ca)
    missing = [ROUTES[i] for i in range(NUM_ROUTES) if i not in set(y_tr.tolist())]
    if missing:
        raise ValueError(f"the training labels lack route(s): {', '.join(missing)}")
    sigma = fit_sigma(X_tr)
    mu = np.asarray(X_tr, dtype=np.float64).mean(axis=0) if centred else None
    Z_tr, Z_ca = apply_scale(X_tr, sigma, mu), apply_scale(X_ca, sigma, mu)

    def fit_eval(C):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            clf = LogisticRegression(C=C, fit_intercept=centred, max_iter=max_iter).fit(Z_tr, y_tr)
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        k = int((clf.predict(Z_ca) == y_ca).sum())
        return k, int(len(y_ca)), clf, {"converged": converged, "n_iter": int(np.max(clf.n_iter_))}

    C, table, clf, info = search_c(fit_eval, grid_exponents, max_expansions)
    head = Head(clf, sigma, mu)
    head.search = info
    return C, table, head


# ---- the prediction --------------------------------------------------------------------------

_PREDICTION = re.compile(r"Prediction:\s*(\d+) of (\d+) right \((\d+\.\d)%\), range (\d+) to (\d+) of \d+ "
                         r"\((\d+\.\d)% to (\d+\.\d)%\)")


def parse_prediction(text: str) -> dict:
    """The one pre-registered prediction line of PROTOCOL.md: point, low, high and n."""
    found = _PREDICTION.findall(text)
    if len(found) != 1:
        raise ValueError(f"the protocol must hold exactly one prediction line, found {len(found)}")
    point, n, _, low, high, _, _ = found[0]
    point, n, low, high = int(point), int(n), int(low), int(high)
    if not 0 <= low <= point <= high <= n:
        raise ValueError(f"the prediction {point} of {n}, range {low} to {high} is not ordered")
    return {"point": point, "low": low, "high": high, "n": n}


def judge_prediction(k: int, point: int, low: int, high: int, n: int = 200) -> dict:
    """Held when k is inside the range, ends included. One sentence says by how much."""
    held = low <= k <= high
    if held:
        rel = (f"equals the point prediction of {point}" if k == point else
               f"is {abs(k - point)} {'above' if k > point else 'below'} the point prediction of {point}")
        sentence = f"{k} of {n} {rel} and inside the range {low} to {high}, so the prediction held."
    elif k > high:
        sentence = f"{k} of {n} is {k - high} above the top of the range {low} to {high}, so the prediction did not hold."
    else:
        sentence = f"{k} of {n} is {low - k} below the bottom of the range {low} to {high}, so the prediction did not hold."
    return {"held": held, "sentence": sentence}


# ---- one split -------------------------------------------------------------------------------

def run_split(rows: list[dict], X, *, centred: bool = False, expected: dict | None = None):
    """Fit on train, choose C and the temperature on calibration, score test once.

    Returns (results dict, the fitted Head, the test logits)."""
    tr.check_rows(rows, expected)
    X = np.asarray(X)
    if X.shape[0] != len(rows):
        raise ValueError(f"features have {X.shape[0]} rows but there are {len(rows)} messages")
    if not np.isfinite(X).all():
        raise ValueError("features contain NaN or infinite values")
    split = np.array([r["split"] for r in rows])
    y = np.array([m.ROUTE_ID[r["label"]] for r in rows])
    clusters = m.cluster_ids(rows)
    t_, c_, e_ = split == "train", split == "calibration", split == "test"
    C, table, head = choose_head(X[t_], y[t_], X[c_], y[c_], centred=centred)
    z_ca, z_te = head.decision_function(X[c_]), head.decision_function(X[e_])
    T = tr.fit_temperature(z_ca, y[c_])
    head.temperature = T
    test, pred = tr._score(z_te, y[e_], clusters[e_])
    train_k = int((head.predict(X[t_]) == y[t_]).sum())
    cal_k = int((head.predict(X[c_]) == y[c_]).sum())
    info = head.search
    head_block = {
        "type": "LogisticRegression", "fit_intercept": bool(centred), "centred": bool(centred), "max_iter": MAX_ITER,
        "scale": SCALE_CENTRED if centred else SCALE_ONLY,
        "C": C, "c_search": table, "c_rule": C_RULE,
        "c_grid_start": info["start_grid"], "c_grid_final": info["final_grid"],
        "c_expansions": info["expansions"], "c_winner_on_edge": info["winner_on_edge"],
        "temperature": T, "temperature_rule": "minimise log loss on the calibration messages",
        "n_features": int(X.shape[1]),
        "sigma": {"min": float(head.sigma.min()), "max": float(head.sigma.max())},
        "train": {"k": train_k, "n": int(t_.sum()), "accuracy": train_k / int(t_.sum())},
        "calibration": {"k": cal_k, "n": int(c_.sum()), "accuracy": cal_k / int(c_.sum())},
    }
    if not all(r["converged"] for r in table):
        bad = [r["C"] for r in table if not r["converged"]]
        head_block["convergence_note"] = f"lbfgs hit max_iter={MAX_ITER} for C in {bad}"
    res = {
        "head": head_block, "test": test,
        "calibration_quality": {"before": tr._quality(z_te, y[e_], 1.0), "after": tr._quality(z_te, y[e_], T),
                                "measured_on": "test messages; T fitted on calibration messages"},
        "bootstrap": {"seed": tr.BOOT_SEED, "n_boot": tr.N_BOOT, "unit": "route:scenario",
                      "n_clusters": int(len(np.unique(clusters[e_])))},
        "test_ids": [r["id"] for r, t in zip(rows, e_) if t],
        "test_pred": [ROUTES[i] for i in pred],
    }
    return res, head, z_te


POST_HOC_NOTE = ("Run after the test count of the primary head was seen, so it is a post hoc addendum in the sense of "
                 "PROTOCOL.md. It repeats the pre-registered comparison row on the folds of task 1.3 and adds no new "
                 "recipe. A comparison row still cannot change the packaged model or the card headline.")


def _cv_summary(cv: dict) -> dict:
    return {"post_hoc": True, "note": POST_HOC_NOTE, "n_folds": cv["n_folds"],
            "per_fold_k": [f["k"] for f in cv["per_fold"]], "per_fold_n": [f["n"] for f in cv["per_fold"]],
            "per_fold_c": [f["C"] for f in cv["per_fold"]], "accuracy": cv["accuracy"], "macro_f1": cv["macro_f1"],
            "pooled": {k: cv["pooled"][k] for k in ("n", "k", "accuracy", "wilson", "cluster_ci", "macro_f1")}}


def comparison_rows(rows: list[dict], last, mean, log=None) -> dict:
    """The two labelled comparison rows of PROTOCOL.md, design item 9. Reported, never packaged.
    Each row also carries a post hoc cross-validation on the folds of task 1.3."""
    specs = {
        "mean_pooled": dict(
            features="mean", centred=False, X=mean,
            description="the mean-pooled features (mean of the final-norm hidden state over all positions) with the "
                        "primary head: scale only, no intercept, the same C grid"),
        "last_centred_intercept": dict(
            features="last", centred=True, X=last,
            description="the last-token features with the usual scikit-learn recipe: training mean subtracted, "
                        "an intercept fitted, the same C grid; shows what the missing bias costs"),
    }
    out = {}
    for name, s in specs.items():
        res, _, _ = run_split(rows, s["X"], centred=s["centred"])
        cv = cross_validate(rows, s["X"], centred=s["centred"])
        out[name] = {"description": s["description"], "features": s["features"], "fit_intercept": s["centred"],
                     "centred": s["centred"], "packaged": False, "can_change_headline": False,
                     "head": res["head"], "test": res["test"], "calibration_quality": res["calibration_quality"],
                     "cv": _cv_summary(cv)}
        if log:
            t, p = res["test"], cv["pooled"]
            log(f"comparison {name}: C={res['head']['C']}  test {t['k']}/{t['n']} = {t['accuracy']:.3f}  "
                f"cluster {t['cluster_ci'][0]:.3f} to {t['cluster_ci'][1]:.3f}  macro-F1 {t['macro_f1']:.3f}  |  "
                f"post hoc cv mean {cv['accuracy']['mean']:.3f}, pooled {p['k']}/{p['n']} "
                f"cluster {p['cluster_ci'][0]:.3f} to {p['cluster_ci'][1]:.3f}")
    return out


# ---- cross-validation ------------------------------------------------------------------------

def cross_validate(rows: list[dict], X, log=None, centred: bool = False) -> dict:
    """Task 1.3's folds and procedure with the Qwen head: the scale, C and head are fitted inside each fold."""
    cv = cv_router.run_cv(rows, np.asarray(X), log=log, fit=lambda a, b, c, d: choose_head(a, b, c, d, centred=centred))
    recipe = ("the training mean is subtracted, the scale is the training standard deviation, and a head with an "
              "intercept is fitted" if centred else
              "the scale (training standard deviation, no mean subtracted) and a head with no intercept are fitted")
    cv["procedure"] = ("per fold: calibration set carved from the other folds by scenario (a fifth of them); on the "
                       f"remaining rows {recipe} for each C; C is chosen by calibration messages right (smaller C on a "
                       "tie; the grid grows by one decade at a winning end, up to twice); the held-out fold is scored "
                       "once and never influences the scale, C or the head")
    cv["c_grid"] = [_c(e) for e in range(min(GRID_EXPONENTS), max(GRID_EXPONENTS) + 1)]
    return cv


# ---- files -----------------------------------------------------------------------------------

def load_features(path: Path, rows: list[dict]):
    """(last, mean, sha256) of the feature file, after the checks of task 1.6's validator."""
    problems = ef.validate_features(Path(path), rows, dim=ef.HIDDEN)
    if problems:
        raise ValueError("; ".join(problems))
    with np.load(path, allow_pickle=False) as z:
        return z["last"].copy(), z["mean"].copy(), verify_sources.sha256_of(Path(path))


def read_cost(log_path: Path) -> dict:
    """The extraction cost of task 1.6, read from its log."""
    text = Path(log_path).read_text()
    done = re.search(r"^done: (\d+) messages in ([0-9.]+) s \(([0-9.]+) s per message\); peak rss (\d+) MB", text, re.M)
    full = re.search(r"^full (float32|bfloat16): pid \d+, .*?, (\d+) threads", text, re.M)
    machine = re.search(r"^Machine: ([^,]+), ([^,]+(?:\([^)]*\))?)", text, re.M)
    if not (done and full and machine):
        raise ValueError(f"{log_path} has no 'done', 'full run' or 'Machine' line to read the cost from")
    return {"source": "release/hf/qwen/extract.log", "machine": f"{machine.group(1)}, {machine.group(2)}",
            "dtype": full.group(1), "threads": int(full.group(2)), "batch_size": 1,
            "messages": int(done.group(1)), "extraction_seconds": float(done.group(2)),
            "seconds_per_message": float(done.group(3)), "peak_rss_mb": int(done.group(4))}


def save_head(path: Path, head: Head) -> None:
    from safetensors.numpy import save_file

    arrays = {"coef": np.ascontiguousarray(head.clf.coef_, dtype=np.float64),
              "sigma": np.ascontiguousarray(head.sigma, dtype=np.float64),
              "temperature": np.array([head.temperature], dtype=np.float64)}
    save_file(arrays, str(path), metadata={"format": "meridian-router-qwen3.5-0.8b-head", "routes": ",".join(ROUTES),
                                           "score_weight": "coef / sigma, no bias"})
    Path(path).chmod(0o644)  # safetensors creates the file owner-only


def _versions() -> dict:
    import sklearn

    return {"python": sys.version.split()[0], "numpy": np.__version__, "scikit-learn": sklearn.__version__}


# ---- main ------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rows", type=Path, default=ROWS_PATH)
    ap.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    ap.add_argument("--features", type=Path, default=FEATURES_PATH)
    ap.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)
    ap.add_argument("--log", type=Path, default=LOG_PATH, help="the extraction log of task 1.6")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    a = ap.parse_args(argv)

    def say(line: str) -> None:
        print(line, flush=True)

    try:
        rows = tr.load_rows(a.rows, a.manifest)
        tr.check_rows(rows)
        last, mean, features_sha = load_features(a.features, rows)
        prediction = parse_prediction(Path(a.protocol).read_text())
        cost = read_cost(a.log)
    except (RuntimeError, ValueError, FileNotFoundError) as e:
        print(f"fit_head: {e}", file=sys.stderr)
        return 1
    say(f"data ok: {len(rows)} rows (800 train, 200 calibration, 200 test); features sha256 {features_sha[:12]}, "
        f"last and mean {last.shape}")
    t0 = time.perf_counter()
    try:
        res, head, _ = run_split(rows, last)
        h, t = res["head"], res["test"]
        say(f"primary head: C={h['C']} (grid {h['c_grid_final'][0]:g} to {h['c_grid_final'][-1]:g}, "
            f"expansions {h['c_expansions'] or 'none'}), T={h['temperature']:.3f}, train {h['train']['k']}/{h['train']['n']}, "
            f"calibration {h['calibration']['k']}/{h['calibration']['n']}  {time.perf_counter() - t0:.1f} s")
        say(f"test {t['k']}/{t['n']} = {t['accuracy']:.3f}  Wilson {t['wilson'][0]:.3f} to {t['wilson'][1]:.3f}  "
            f"cluster {t['cluster_ci'][0]:.3f} to {t['cluster_ci'][1]:.3f}  macro-F1 {t['macro_f1']:.3f}  "
            f"weakest {t['weakest_route']['route']} (F1 {t['weakest_route']['f1']:.3f})")
        verdict = judge_prediction(t["k"], prediction["point"], prediction["low"], prediction["high"], prediction["n"])
        say(f"prediction_held: {str(verdict['held']).lower()}  {verdict['sentence']}")
        cv = cross_validate(rows, last, log=say)
        single = res["test"]
        cv["single_split"] = {"k": single["k"], "n": single["n"], "accuracy": single["accuracy"],
                              "cluster_ci": single["cluster_ci"], "macro_f1": single["macro_f1"]}
        cv["headline"] = cv_router.headline(cv["accuracy"]["mean"], single["accuracy"])
        pooled, acc = cv["pooled"], cv["accuracy"]
        say(f"cv mean {acc['mean']:.3f} (range {acc['min']:.3f} to {acc['max']:.3f}, sd {acc['sd']:.3f})  "
            f"pooled {pooled['k']}/{pooled['n']} cluster {pooled['cluster_ci'][0]:.3f} to {pooled['cluster_ci'][1]:.3f}  "
            f"single split {single['accuracy']:.3f}  difference {cv['headline']['difference_points']:+.1f} points  "
            f"headline: {cv['headline']['figure']}")
        comparisons = comparison_rows(rows, last, mean, log=say)
    except ValueError as e:
        print(f"fit_head: {e}", file=sys.stderr)
        return 1

    a.out.mkdir(parents=True, exist_ok=True)
    save_head(a.out / "head.safetensors", head)
    preds = [{"id": i, "pred": p} for i, p in zip(res.pop("test_ids"), res.pop("test_pred"))]
    (a.out / "test_predictions.json").write_text(json.dumps(preds, indent=1) + "\n")
    out = {
        "task": "1.7 of docs/hf_release_plan.md",
        "protocol": "release/hf/qwen/PROTOCOL.md",
        "model": {"repo": ef.REPO, "revision": ef.REVISION, "dtype": "float32", "backbone": "frozen, unmodified",
                  "pooling": "last token: the final-norm hidden state at the last token, the input of `score`",
                  "max_length": ef.MAX_LENGTH, "n_features": ef.HIDDEN},
        "data": {"file": "release/hf/sources/meridian_triage.jsonl",
                 "sha256": hashlib.sha256(Path(a.rows).read_bytes()).hexdigest(),
                 "split_sizes": {"train": 800, "calibration": 200, "test": 200}},
        "features": {"file": "release/hf/sources/qwen_features.npz", "sha256": features_sha,
                     "arrays": {"last": "primary head and comparison row 2", "mean": "comparison row 1"}},
        **res,
        "prediction": {"source": "release/hf/qwen/PROTOCOL.md", **prediction, "k": res["test"]["k"],
                       "held": verdict["held"], "sentence": verdict["sentence"]},
        "prediction_held": verdict["held"],
        "cv": cv,
        "comparison_rows": comparisons,
        "cost": cost,
        "versions": _versions(),
        "files": {"head": "head.safetensors", "test_predictions": "test_predictions.json",
                  "features": "release/hf/sources/qwen_features.npz"},
    }
    (a.out / "results.json").write_text(json.dumps(out, indent=2) + "\n")
    say(f"wrote {a.out / 'results.json'}, head.safetensors and test_predictions.json  ({time.perf_counter() - t0:.1f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
