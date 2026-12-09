"""Train, calibrate and score the bge-small head for the Hugging Face release (task 1.2).

    .venv/bin/python release/hf/train_router.py [--rows PATH] [--manifest PATH] [--out DIR]

Steps, in order:
  1. Check the data against release/hf/sources/MANIFEST.md (a changed file stops the run).
  2. Embed the 1,200 messages with BAAI/bge-small-en-v1.5 at a pinned revision: CLS pooling,
     L2-normalised, max length 256. One flushed line per 100 messages.
  3. Fit LogisticRegression(max_iter=2000) on the 800 training messages for each C in C_GRID and
     keep the C with the most calibration messages right (the smaller C on a tie).
  4. Fit one temperature on the 200 calibration messages by minimising their log loss.
  5. Score the 200 test messages once.
  6. Write results.json, head.safetensors, features.npz and test_predictions.json to --out.

No pickle or joblib is used: the head is two float arrays in a safetensors file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import meridian as m  # noqa: E402  (wilson, cluster_bootstrap_ci, cluster_ids, encode, ROUTES)
import verify_sources  # noqa: E402

ROUTES = m.ROUTES
REPO = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"  # reported by the Hub on 2026-12-09
POOLING, MAX_LENGTH = "cls", 256
C_GRID = (0.1, 1, 10, 100)
BOOT_SEED, N_BOOT = 0, 5000
EXPECTED_SPLITS = {"train": 800, "calibration": 200, "test": 200}
SOURCES = HERE / "sources"
ROWS_PATH = SOURCES / "meridian_triage.jsonl"
MANIFEST_PATH = SOURCES / "MANIFEST.md"
OUT_DIR = HERE / "bge"


# ---- data ------------------------------------------------------------------------------------

def check_rows(rows: list[dict], expected: dict | None = None) -> None:
    """Raise ValueError unless the rows are the documented Meridian shape."""
    expected = EXPECTED_SPLITS if expected is None else expected
    if not rows:
        raise ValueError("no rows to check")
    unknown = sorted({r["label"] for r in rows} - set(ROUTES))
    if unknown:
        raise ValueError(f"unknown route label(s): {', '.join(unknown)}")
    counts = {s: sum(r["split"] == s for r in rows) for s in expected}
    stray = sorted({r["split"] for r in rows} - set(expected))
    if stray:
        raise ValueError(f"unknown split(s): {', '.join(stray)}")
    for split, want in expected.items():
        if counts[split] != want:
            raise ValueError(f"{split} has {counts[split]} rows, expected {want}")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("row ids are not unique")
    where: dict[str, str] = {}
    for cluster, r in zip(m.cluster_ids(rows), rows):
        if where.setdefault(cluster, r["split"]) != r["split"]:
            raise ValueError(f"scenario {cluster} straddles splits")


def load_rows(path: Path = ROWS_PATH, manifest: Path | None = MANIFEST_PATH) -> list[dict]:
    """Read the Meridian rows. With a manifest, a missing or changed file raises RuntimeError."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"data file not found: {path}")
    if manifest is not None:
        problems = verify_sources.verify(Path(manifest))
        if problems:
            raise RuntimeError("data does not match the manifest: " + "; ".join(problems))
    return [json.loads(line) for line in path.read_text().splitlines()]


# ---- embedding -------------------------------------------------------------------------------

def embed(texts: list[str], chunk: int = 100) -> np.ndarray:
    """bge-small CLS embeddings at the pinned revision, with one flushed line per chunk."""
    from transformers import AutoModel, AutoTokenizer

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(REPO, revision=REVISION)
    mod = AutoModel.from_pretrained(REPO, revision=REVISION).eval()
    print(f"model loaded in {time.perf_counter() - t0:.1f} s (revision {REVISION[:8]})", flush=True)
    out = []
    t0 = time.perf_counter()
    for i in range(0, len(texts), chunk):
        e = m.encode("bge-small", texts[i : i + chunk], max_length=MAX_LENGTH, _loaded=(tok, mod))
        out.append(e)
        print(f"embedded {min(i + chunk, len(texts)):5d}/{len(texts)}  {time.perf_counter() - t0:6.1f} s  "
              f"mean norm {np.linalg.norm(e, axis=1).mean():.4f}", flush=True)
    return np.concatenate(out).astype(np.float32)


# ---- fitting and numbers ---------------------------------------------------------------------

def _softmax(z: np.ndarray) -> np.ndarray:
    from scipy.special import softmax

    return softmax(z, axis=1)


def nll(logits: np.ndarray, y: np.ndarray, T: float = 1.0) -> float:
    from scipy.special import logsumexp

    z = logits / T
    return float(-(z - logsumexp(z, axis=1, keepdims=True))[np.arange(len(y)), y].mean())


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """The T that minimises log loss of softmax(logits / T). T below 1 sharpens, above 1 softens."""
    from scipy.optimize import minimize_scalar

    return float(minimize_scalar(lambda t: nll(logits, y, t), bounds=(0.05, 20), method="bounded").x)


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error: confidence against accuracy in equal-width confidence bins."""
    conf, hit = probs.max(1), probs.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (conf > lo) & (conf <= hi)
        if s.any():
            total += s.mean() * abs(hit[s].mean() - conf[s].mean())
    return float(total)


def choose_c(X_tr, y_tr, X_ca, y_ca, grid=C_GRID):
    """Fit one head per C; return (best C, one table row per C, the fitted head for that C)."""
    from sklearn.linear_model import LogisticRegression

    if len(np.unique(y_tr)) < 2:
        raise ValueError("the training labels need at least two classes")
    table, best = [], None
    for C in grid:
        clf = LogisticRegression(C=C, max_iter=2000).fit(X_tr, y_tr)
        k = int((clf.predict(X_ca) == y_ca).sum())
        table.append({"C": C, "calibration_correct": k, "calibration_n": int(len(y_ca))})
        if best is None or k > best[0]:  # strict: a tie keeps the smaller C
            best = (k, C, clf)
    return best[1], table, best[2]


def _quality(logits, y, T):
    out = {"nll": nll(logits, y, T)}
    P = _softmax(logits / T)
    for b in (10, 15, 30):
        out[f"ece_{b}"] = ece(P, y, b)
    out["mean_confidence"] = float(P.max(1).mean())
    return out


def _score(logits, y, clusters):
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    pred = logits.argmax(1)
    correct = pred == y
    k, n = int(correct.sum()), int(len(y))
    labels = list(range(len(ROUTES)))
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    macro = precision_recall_fscore_support(y, pred, labels=labels, average="macro", zero_division=0)
    cm = confusion_matrix(y, pred, labels=labels)
    per = {ROUTES[i]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
           for i in labels}
    worst = min(per, key=lambda route: (per[route]["f1"], route))
    return {
        "n": n, "k": k, "accuracy": k / n,
        "wilson": [float(v) for v in m.wilson(k, n)],
        "cluster_ci": [float(v) for v in m.cluster_bootstrap_ci(correct.astype(float), clusters, N_BOOT, BOOT_SEED)],
        "macro_precision": float(macro[0]), "macro_recall": float(macro[1]), "macro_f1": float(macro[2]),
        "route_order": list(ROUTES), "per_route": per,
        "weakest_route": {"route": worst, **per[worst], "rule": "lowest F1"},
        "confusion_matrix": cm.tolist(),
    }, pred


def fit_and_score(rows: list[dict], X: np.ndarray, expected: dict | None = None):
    """Fit the head on train, choose C and T on calibration, score test once.

    Returns (results dict for results.json, head arrays {coef, intercept, temperature})."""
    check_rows(rows, expected)
    if X.shape[0] != len(rows):
        raise ValueError(f"features have {X.shape[0]} rows but there are {len(rows)} messages")
    if np.isnan(X).any():
        raise ValueError("features contain NaN")
    split = np.array([r["split"] for r in rows])
    y = np.array([m.ROUTE_ID[r["label"]] for r in rows])
    clusters = m.cluster_ids(rows)
    tr, ca, te = split == "train", split == "calibration", split == "test"
    C, table, clf = choose_c(X[tr], y[tr], X[ca], y[ca])
    z_ca, z_te = clf.decision_function(X[ca]), clf.decision_function(X[te])
    T = fit_temperature(z_ca, y[ca])
    test, pred = _score(z_te, y[te], clusters[te])
    train_k = int((clf.predict(X[tr]) == y[tr]).sum())
    cal_k = int((clf.predict(X[ca]) == y[ca]).sum())
    res = {
        "split_sizes": {s: int((split == s).sum()) for s in ("train", "calibration", "test")},
        "head": {"type": "LogisticRegression", "max_iter": 2000, "C": C, "c_search": table,
                 "c_rule": "most calibration messages right; the smaller C on a tie",
                 "temperature": T, "temperature_rule": "minimise log loss on the calibration messages",
                 "n_features": int(X.shape[1]),
                 "train": {"k": train_k, "n": int(tr.sum()), "accuracy": train_k / int(tr.sum())},
                 "calibration": {"k": cal_k, "n": int(ca.sum()), "accuracy": cal_k / int(ca.sum())}},
        "test": test,
        "calibration_quality": {"before": _quality(z_te, y[te], 1.0), "after": _quality(z_te, y[te], T),
                                "measured_on": "test messages; T fitted on calibration messages"},
        "bootstrap": {"seed": BOOT_SEED, "n_boot": N_BOOT, "unit": "route:scenario",
                      "n_clusters": int(len(np.unique(clusters[te])))},
        "test_ids": [r["id"] for r, t in zip(rows, te) if t],
        "test_pred": [ROUTES[i] for i in pred],
    }
    head = {"coef": clf.coef_.astype(np.float32), "intercept": clf.intercept_.astype(np.float32),
            "temperature": np.array([T], dtype=np.float32)}
    return res, head


# ---- head file -------------------------------------------------------------------------------

def save_head(path: Path, head: dict) -> None:
    from safetensors.numpy import save_file

    save_file({k: np.ascontiguousarray(v) for k, v in head.items()}, str(path),
              metadata={"format": "meridian-router-bge-small-head", "routes": ",".join(ROUTES)})
    Path(path).chmod(0o644)  # safetensors creates the file owner-only


def load_head(path: Path) -> dict:
    from safetensors.numpy import load_file

    return load_file(str(path))


# ---- main ------------------------------------------------------------------------------------

def _versions() -> dict:
    import sklearn
    import torch
    import transformers

    return {"python": sys.version.split()[0], "numpy": np.__version__, "scikit-learn": sklearn.__version__,
            "torch": torch.__version__, "transformers": transformers.__version__}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rows", type=Path, default=ROWS_PATH)
    ap.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    a = ap.parse_args(argv)
    try:
        rows = load_rows(a.rows, a.manifest)
        check_rows(rows)
    except (RuntimeError, ValueError, FileNotFoundError) as e:
        print(f"train_router: {e}", file=sys.stderr)
        return 1
    X = embed([r["text"] for r in rows])
    res, head = fit_and_score(rows, X)
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez(a.out / "features.npz", ids=np.array([r["id"] for r in rows]), embeddings=X)
    save_head(a.out / "head.safetensors", head)
    preds = [{"id": i, "pred": p} for i, p in zip(res.pop("test_ids"), res.pop("test_pred"))]
    (a.out / "test_predictions.json").write_text(json.dumps(preds, indent=1) + "\n")
    out = {
        "task": "1.2 of docs/hf_release_plan.md",
        "model": {"repo": REPO, "revision": REVISION, "pooling": POOLING, "normalized": True,
                  "max_length": MAX_LENGTH},
        "data": {"file": "release/hf/sources/meridian_triage.jsonl",
                 "sha256": hashlib.sha256(Path(a.rows).read_bytes()).hexdigest(),
                 "split_sizes": res.pop("split_sizes")},
        **res,
        "versions": _versions(),
        "files": {"head": "head.safetensors", "features": "features.npz", "test_predictions": "test_predictions.json"},
    }
    (a.out / "results.json").write_text(json.dumps(out, indent=2) + "\n")
    t = out["test"]
    print(f"test {t['k']}/{t['n']} = {t['accuracy']:.3f}  Wilson {t['wilson'][0]:.3f} to {t['wilson'][1]:.3f}  "
          f"cluster {t['cluster_ci'][0]:.3f} to {t['cluster_ci'][1]:.3f}  macro-F1 {t['macro_f1']:.3f}  "
          f"C={out['head']['C']}  T={out['head']['temperature']:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
