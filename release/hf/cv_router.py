"""Grouped 5-fold cross-validation for the bge-small head (task 1.3 of docs/hf_release_plan.md).

    .venv/bin/python release/hf/cv_router.py [--rows PATH] [--manifest PATH] [--features PATH] [--results PATH]

Why: the single 800/200/200 split scores 200 messages from 40 scenarios, so one unlucky scenario
moves the figure by 2.5 points. Cross-validation scores all 1,200 messages, each one by a head
that never saw its scenario.

Steps, in order:
  1. Check the data against release/hf/sources/MANIFEST.md and the features against the messages
     (same ids, same order) and against the data hash recorded in results.json.
  2. Split the 240 scenarios (route:scenario, five variants each) into 5 folds, stratified by route.
  3. For each fold, carve a calibration set out of the other four folds (by scenario, about a fifth
     of them), fit the head on the rest for each C in the grid, keep the C with the most calibration
     messages right (the smaller C on a tie), and score the held-out fold once. This is task 1.2's
     procedure, run inside the training part, so no C is chosen on a message the fold is tested on.
  4. Add a `cv` entry to results.json and leave every other key alone. One flushed line per fold.

train_router.py rewrites results.json from nothing: run this script after it, never before.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import meridian as m  # noqa: E402  (wilson, cluster_bootstrap_ci, cluster_ids, ROUTES, ROUTE_ID)
import train_router as tr  # noqa: E402  (load_rows, check_rows, choose_c)

ROUTES = m.ROUTES
C_GRID = tr.C_GRID
N_FOLDS, SEED = 5, 0
N_BOOT, BOOT_SEED = tr.N_BOOT, tr.BOOT_SEED
MARGIN_POINTS = 3.0
BGE = HERE / "bge"
FEATURES_PATH = BGE / "features.npz"
RESULTS_PATH = BGE / "results.json"


# ---- folds -----------------------------------------------------------------------------------

def make_folds(y: np.ndarray, groups: np.ndarray, n_folds: int = N_FOLDS, seed: int = SEED):
    """(train_idx, test_idx) per fold. A scenario is always whole in one fold; routes are balanced."""
    from sklearn.model_selection import StratifiedGroupKFold

    y, groups = np.asarray(y), np.asarray(groups)
    if len(y) != len(groups):
        raise ValueError(f"labels and groups must have the same length, got {len(y)} and {len(groups)}")
    n_groups = len(np.unique(groups))
    if n_groups < n_folds:
        raise ValueError(f"{n_groups} scenarios cannot fill {n_folds} folds")
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return [(a, b) for a, b in splitter.split(np.zeros(len(y)), y, groups)]


def inner_split(y: np.ndarray, groups: np.ndarray, seed: int = SEED):
    """(train_idx, calibration_idx) inside one fold's training rows: about a fifth of its scenarios
    go to calibration, chosen by scenario and balanced by route."""
    return make_folds(y, groups, 5, seed)[0]


# ---- scoring ---------------------------------------------------------------------------------

def _prf(y, pred):
    from sklearn.metrics import precision_recall_fscore_support

    labels = list(range(len(ROUTES)))
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    macro = precision_recall_fscore_support(y, pred, labels=labels, average="macro", zero_division=0)
    return p, r, f, s, macro


def _spread(values) -> dict:
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "min": float(v.min()), "max": float(v.max())}


def run_cv(rows: list[dict], X: np.ndarray, n_folds: int = N_FOLDS, seed: int = SEED, log=None,
           fit=None) -> dict:
    """Grouped cross-validation. Returns the `cv` entry for results.json (without the comparison
    against the single split, which needs results.json: see headline).

    `fit(X_train, y_train, X_calibration, y_calibration)` returns (C, table, predictor) like
    train_router.choose_c, which is the default. The Qwen head (release/hf/qwen/fit_head.py) passes its
    own, so it runs inside these same folds. The predictor must have `.predict(X)`."""
    from sklearn.metrics import confusion_matrix

    if not rows:
        raise ValueError("no rows to cross-validate")
    unknown = sorted({r["label"] for r in rows} - set(ROUTES))
    if unknown:
        raise ValueError(f"unknown route label(s): {', '.join(unknown)}")
    if X.shape[0] != len(rows):
        raise ValueError(f"features have {X.shape[0]} rows but there are {len(rows)} messages")
    if np.isnan(X).any():
        raise ValueError("features contain NaN")
    fit = tr.choose_c if fit is None else fit
    y = np.array([m.ROUTE_ID[r["label"]] for r in rows])
    groups = m.cluster_ids(rows)
    folds = make_folds(y, groups, n_folds, seed)

    pred_all = np.full(len(rows), -1)
    per_fold = []
    for i, (a, b) in enumerate(folds):
        t0 = time.perf_counter()
        itr, ical = inner_split(y[a], groups[a], seed + i)
        C, table, clf = fit(X[a][itr], y[a][itr], X[a][ical], y[a][ical])
        pred = clf.predict(X[b])
        pred_all[b] = pred
        k, n = int((pred == y[b]).sum()), int(len(b))
        *_, macro = _prf(y[b], pred)
        row = {
            "fold": i + 1, "n": n, "n_groups": int(len(np.unique(groups[b]))), "k": k, "accuracy": k / n,
            "macro_precision": float(macro[0]), "macro_recall": float(macro[1]), "macro_f1": float(macro[2]),
            "C": C, "c_search": table,
            "inner_train_n": int(len(itr)), "inner_calibration_n": int(len(ical)),
            "inner_calibration_correct": next(t["calibration_correct"] for t in table if t["C"] == C),
        }
        per_fold.append(row)
        if log is not None:
            log(f"fold {i + 1}/{n_folds}  test {n} ({row['n_groups']} scenarios)  C={C}  "
                f"right {k}/{n} = {k / n:.3f}  macro-F1 {row['macro_f1']:.3f}  "
                f"{time.perf_counter() - t0:.1f} s")

    assert (pred_all >= 0).all(), "a message was never held out"
    correct = pred_all == y
    k, n = int(correct.sum()), int(len(y))
    p, r, f, s, macro = _prf(y, pred_all)
    per_route = {ROUTES[j]: {"precision": float(p[j]), "recall": float(r[j]), "f1": float(f[j]), "support": int(s[j])}
                 for j in range(len(ROUTES))}
    worst = min(per_route, key=lambda route: (per_route[route]["f1"], route))
    return {
        "n_folds": n_folds, "seed": seed, "n_groups": int(len(np.unique(groups))),
        "grouping": "route:scenario (the five variants of one situation share a group)",
        "splitter": f"StratifiedGroupKFold(n_splits={n_folds}, shuffle=True, random_state={seed}), stratified by route",
        "procedure": ("per fold: calibration set carved from the other folds by scenario (a fifth of them), "
                      "head fitted on the rest for each C, C chosen by calibration messages right "
                      "(smaller C on a tie), held-out fold scored once; the held-out fold never "
                      "influences C or the head"),
        "c_grid": list(C_GRID),
        "per_fold": per_fold,
        "accuracy": _spread([f_["accuracy"] for f_ in per_fold]) | {
            "range": [min(f_["accuracy"] for f_ in per_fold), max(f_["accuracy"] for f_ in per_fold)]},
        "macro_precision": _spread([f_["macro_precision"] for f_ in per_fold]),
        "macro_recall": _spread([f_["macro_recall"] for f_ in per_fold]),
        "macro_f1": _spread([f_["macro_f1"] for f_ in per_fold]),
        "pooled": {
            "n": n, "k": k, "accuracy": k / n,
            "wilson": [float(v) for v in m.wilson(k, n)],
            "cluster_ci": [float(v) for v in m.cluster_bootstrap_ci(correct.astype(float), groups, N_BOOT, BOOT_SEED)],
            "macro_precision": float(macro[0]), "macro_recall": float(macro[1]), "macro_f1": float(macro[2]),
            "route_order": list(ROUTES), "per_route": per_route,
            "weakest_route": {"route": worst, **per_route[worst], "rule": "lowest F1"},
            "confusion_matrix": confusion_matrix(y, pred_all, labels=list(range(len(ROUTES)))).tolist(),
        },
        "bootstrap": {"seed": BOOT_SEED, "n_boot": N_BOOT, "unit": "route:scenario",
                      "note": "the Wilson interval treats the messages as independent and is too narrow; "
                              "the cluster interval is the one to quote"},
    }


def headline(cv_mean: float, single_split_accuracy: float, margin_points: float = MARGIN_POINTS) -> dict:
    """The plan's rule: the card headline is the CV figure if the CV mean is more than
    `margin_points` below the single split. Strictly more: exactly 3.0 keeps the single split."""
    diff = (cv_mean - single_split_accuracy) * 100
    drop = round(-diff, 9)  # 0.97 - 0.94 is 0.03000000000000003 in floats; compare at 9 decimals
    return {
        "rule": (f"the card headline is the CV figure when the CV mean is more than {margin_points:g} "
                 f"points below the single split; otherwise the single split"),
        "difference_points": diff,
        "figure": "cv" if drop > margin_points else "single_split",
    }


# ---- files -----------------------------------------------------------------------------------

def load_features(path: Path, rows: list[dict]) -> np.ndarray:
    """The embeddings in `path`, checked row by row against the messages."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"features file not found: {path}")
    z = np.load(path, allow_pickle=False)
    ids, X = z["ids"], z["embeddings"]
    if len(ids) != len(rows) or X.shape[0] != len(rows):
        raise ValueError(f"features file has {len(ids)} ids and {X.shape[0]} embeddings "
                         f"but there are {len(rows)} messages")
    for i, (got, r) in enumerate(zip(ids, rows)):
        if str(got) != r["id"]:
            raise ValueError(f"features row {i} is for {str(got)!r} but the messages file has {r['id']!r}")
    return X.astype(np.float32)


def read_results(path: Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"results file not found: {path}")
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as e:
        raise ValueError(f"{path} is not valid JSON: {e}") from e


def add_cv(path: Path, cv: dict) -> None:
    """Set the `cv` key in results.json and keep every other key. A rerun replaces `cv`.
    Written to a temporary file first, so a failure leaves the original untouched."""
    path = Path(path)
    data = read_results(path)
    data["cv"] = cv
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


# ---- main ------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rows", type=Path, default=tr.ROWS_PATH)
    ap.add_argument("--manifest", type=Path, default=tr.MANIFEST_PATH)
    ap.add_argument("--features", type=Path, default=FEATURES_PATH)
    ap.add_argument("--results", type=Path, default=RESULTS_PATH)
    a = ap.parse_args(argv)
    try:
        results = read_results(a.results)
    except FileNotFoundError as e:
        print(f"cv_router: {e}; run release/hf/train_router.py first", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"cv_router: {e}", file=sys.stderr)
        return 1
    try:
        rows = tr.load_rows(a.rows, a.manifest)
        tr.check_rows(rows)
        X = load_features(a.features, rows)
        sha = hashlib.sha256(Path(a.rows).read_bytes()).hexdigest()
        if results.get("data", {}).get("sha256") != sha:
            raise ValueError(f"{a.results} was written for different data (its sha256 differs from {a.rows})")
        single = results["test"]
        cv = run_cv(rows, X, log=lambda s: print(s, flush=True))
    except (RuntimeError, ValueError, FileNotFoundError, KeyError) as e:
        print(f"cv_router: {e!r}" if isinstance(e, KeyError) else f"cv_router: {e}", file=sys.stderr)
        return 1
    cv["single_split"] = {"k": single["k"], "n": single["n"], "accuracy": single["accuracy"],
                          "cluster_ci": single["cluster_ci"], "macro_f1": single["macro_f1"]}
    cv["headline"] = headline(cv["accuracy"]["mean"], single["accuracy"])
    add_cv(a.results, cv)
    acc, pooled, h = cv["accuracy"], cv["pooled"], cv["headline"]
    print(f"cv mean {acc['mean']:.3f} (range {acc['min']:.3f} to {acc['max']:.3f}, sd {acc['sd']:.3f})  "
          f"macro-F1 {cv['macro_f1']['mean']:.3f}  pooled {pooled['k']}/{pooled['n']} "
          f"cluster {pooled['cluster_ci'][0]:.3f} to {pooled['cluster_ci'][1]:.3f}  "
          f"single split {single['accuracy']:.3f}  difference {h['difference_points']:+.1f} points  "
          f"headline: {h['figure']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
