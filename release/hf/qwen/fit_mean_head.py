"""Save the mean-pooled head of the Qwen router repo (task 1.1 of docs/hf_meanpool_plan.md).

    .venv/bin/python release/hf/qwen/fit_mean_head.py [--rows P] [--manifest P] [--features P] [--results P] [--out DIR]

The comparison row `mean_pooled` of results.json was fitted by fit_head.py and never saved. This script fits it again
with the same functions, the same rule and the same features (the `mean` array of release/hf/sources/qwen_features.npz,
1,200 x 1,024), and writes it as `head_mean_pooled.safetensors` beside head.safetensors:

  coef         8 x 1,024, float64, the fitted logistic coefficients (no intercept)
  sigma        1,024, float64, the standard deviation of each feature over the 800 training rows
  temperature  one float64, fitted on the 200 calibration messages
  weight       8 x 1,024, float64, `coef / sigma`: the weight that sees the raw mean vector (the loader uses this one)

C is chosen on the calibration messages by the primary rule (fit_head.C_RULE) and the 200 test messages are scored
once. The script then refuses to write anything unless the fit reproduces the stored row (test count, C, confusion
matrix), reads the saved file back, recomputes the 200 test predictions from `weight` and the features alone and
checks that none differs from the fit. Last, it sets the `mean_pooled_head` key of results.json and keeps every other
key. fit_head.py rewrites results.json from nothing, so run this script after it and after baselines.py, never before.

The head is post hoc: it was chosen after the test count of the last-token head was known (PROTOCOL.md).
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
HF = HERE.parent
ROOT = HF.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HF))
sys.path.insert(0, str(HERE))

import fit_head as fh  # noqa: E402  (run_split, load_features, C_RULE, paths)
import meridian as m  # noqa: E402  (ROUTES)
import train_router as tr  # noqa: E402  (load_rows)

ROUTES = m.ROUTES
HEAD_NAME = "head_mean_pooled.safetensors"
RESULTS_PATH = HERE / "results.json"
FORMAT = "meridian-router-qwen3.5-0.8b-head-mean-pooled"
POOLING = "mean of the final-norm hidden state over the attention mask"
NOTE = ("This head was chosen after the test count of the last-token head was known. The protocol fixed the "
        "last-token head as primary before any test message was scored, so the mean-pooled result is post hoc.")


def fit(rows: list[dict], mean):
    """Fit on train, choose C and the temperature on calibration, score test once. Returns (results dict, Head)."""
    res, head, _ = fh.run_split(rows, mean, centred=False)
    return res, head


def write_safetensors(path: Path, arrays: dict, metadata: dict) -> None:
    """Write float64 arrays in the safetensors layout with the metadata and the tensors in sorted order.

    `safetensors.numpy.save_file` writes the metadata keys in a different order on every call, so two runs give two
    different files. The layout is 8 bytes (little-endian header length), a JSON header padded with spaces to a
    multiple of 8, then the raw little-endian data in the header's tensor order."""
    header, chunks, offset = {"__metadata__": dict(sorted(metadata.items()))}, [], 0
    for name in sorted(arrays):
        raw = np.ascontiguousarray(arrays[name], dtype="<f8").tobytes()
        header[name] = {"dtype": "F64", "shape": list(np.shape(arrays[name])), "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)
    head = json.dumps(header, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 8)
    Path(path).write_bytes(len(head).to_bytes(8, "little") + head + b"".join(chunks))


def save_head(path: Path, head) -> None:
    """Write coef, sigma, temperature and weight (= coef / sigma) as float64, through a temporary file, and read
    the file back with safetensors to check that every array came out exactly as it went in."""
    from safetensors import safe_open

    if head.mu is not None or head.clf.fit_intercept:
        raise ValueError("this head has a centring or an intercept, and the mean-pooled head has neither")
    coef = np.ascontiguousarray(head.clf.coef_, dtype=np.float64)
    sigma = np.ascontiguousarray(head.sigma, dtype=np.float64)
    arrays = {"coef": coef, "sigma": sigma, "temperature": np.array([head.temperature], dtype=np.float64),
              "weight": np.ascontiguousarray(coef / sigma, dtype=np.float64)}
    meta = {"format": FORMAT, "routes": ",".join(ROUTES), "pooling": POOLING, "post_hoc": "true",
            "weight": "coef / sigma, no bias"}
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    try:
        write_safetensors(tmp, arrays, meta)
        with safe_open(str(tmp), framework="numpy") as f:
            if f.metadata() != meta or sorted(f.keys()) != sorted(arrays) or any(
                    not np.array_equal(f.get_tensor(k), v) or f.get_tensor(k).dtype != np.float64
                    for k, v in arrays.items()):
                raise RuntimeError(f"{path.name} does not read back as the arrays and metadata that were written")
        tmp.chmod(0o644)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def predict_from_file(path: Path, features) -> np.ndarray:
    """Route ids from the head file and a matrix of mean vectors alone: argmax of `features @ weight.T`."""
    from safetensors import safe_open

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"head file not found: {path}")
    with safe_open(str(path), framework="numpy") as f:
        if "weight" not in f.keys():
            raise ValueError(f"{path.name} has no array weight")
        weight = f.get_tensor("weight")
    X = np.asarray(features, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != weight.shape[1]:
        raise ValueError(f"expected a matrix with {weight.shape[1]} columns (the mean vectors), got shape {X.shape}")
    return (X @ weight.T).argmax(axis=1)


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_results(path: Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"results file not found: {path}")
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        raise ValueError(f"{path} is not valid JSON: {e}") from e
    row = data.get("comparison_rows", {}).get("mean_pooled") if isinstance(data, dict) else None
    if not row:
        raise ValueError(f"{path} has no comparison_rows.mean_pooled row: run release/hf/qwen/fit_head.py first")
    return data


def check_against_stored(res: dict, stored: dict) -> None:
    """The fit must give the stored comparison row: same test count, C and confusion matrix."""
    k, n = res["test"]["k"], res["test"]["n"]
    if k != stored["test"]["k"]:
        raise ValueError(f"the fit gives {k} of {n} right but results.json stores {stored['test']['k']} of "
                         f"{stored['test']['n']} for comparison_rows.mean_pooled")
    if res["head"]["C"] != stored["head"]["C"]:
        raise ValueError(f"the fit chose C={res['head']['C']} but results.json stores C={stored['head']['C']}")
    if res["test"]["confusion_matrix"] != stored["test"]["confusion_matrix"]:
        raise ValueError("the fit gives another confusion matrix than comparison_rows.mean_pooled")


def block_for(path: Path, res: dict, head, rows: list[dict], mean, features_sha: str) -> dict:
    """The `mean_pooled_head` block, with the test count recomputed from the saved file alone."""
    test = np.array([r["split"] == "test" for r in rows])
    y = np.array([m.ROUTE_ID[r["label"]] for r in rows])[test]
    pred = predict_from_file(path, mean[test])
    fit_pred = [m.ROUTE_ID[p] for p in res["test_pred"]]
    differing = int((pred != np.array(fit_pred)).sum())
    k = int((pred == y).sum())
    if differing:
        raise RuntimeError(f"{differing} of {len(pred)} test predictions recomputed from {Path(path).name} differ "
                           f"from the fit")
    if k != res["test"]["k"]:
        raise RuntimeError(f"the file gives {k} of {len(pred)} right, the fit {res['test']['k']}")
    return {
        "post_hoc": True, "note": NOTE, "source": "comparison_rows.mean_pooled",
        "file": HEAD_NAME, "sha256": _sha256(path), "bytes": Path(path).stat().st_size,
        "arrays": {"coef": "8 x 1,024 float64, fitted on features divided by sigma, no intercept",
                   "sigma": "1,024 float64, standard deviation over the 800 training rows",
                   "temperature": "1 float64, fitted on the 200 calibration messages",
                   "weight": "8 x 1,024 float64, coef / sigma: multiplies the raw mean vector"},
        "pooling": POOLING,
        "features": {"file": "release/hf/sources/qwen_features.npz", "sha256": features_sha, "array": "mean"},
        "C": res["head"]["C"], "c_rule": fh.C_RULE, "temperature": res["head"]["temperature"],
        "test": {"k": k, "n": int(len(pred))}, "differing_from_fit": differing,
        "test_ids": [r["id"] for r in rows if r["split"] == "test"], "test_pred": [ROUTES[i] for i in pred],
    }


def add_block(path: Path, data: dict, block: dict) -> None:
    """Set the `mean_pooled_head` key and keep every other key, through a temporary file."""
    path = Path(path)
    data = dict(data)
    data["mean_pooled_head"] = block
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rows", type=Path, default=fh.ROWS_PATH)
    ap.add_argument("--manifest", type=Path, default=fh.MANIFEST_PATH)
    ap.add_argument("--features", type=Path, default=fh.FEATURES_PATH)
    ap.add_argument("--results", type=Path, default=RESULTS_PATH, help="the results.json that gets the new block")
    ap.add_argument("--out", type=Path, default=HERE, help="the folder that gets head_mean_pooled.safetensors")
    a = ap.parse_args(argv)

    def say(line: str) -> None:
        print(line, flush=True)

    t0 = time.perf_counter()
    try:
        if not a.features.is_file():
            raise FileNotFoundError(f"feature file not found: {a.features}")
        data = read_results(a.results)
        rows = tr.load_rows(a.rows, a.manifest)
        tr.check_rows(rows)
        _, mean, features_sha = fh.load_features(a.features, rows)
        say(f"data ok: {len(rows)} rows; features sha256 {features_sha[:12]}, mean {mean.shape}")
        res, head = fit(rows, mean)
        h, t = res["head"], res["test"]
        say(f"mean-pooled head: C={h['C']} (grid {h['c_grid_final'][0]:g} to {h['c_grid_final'][-1]:g}, "
            f"expansions {h['c_expansions'] or 'none'}), T={h['temperature']:.3f}, train {h['train']['k']}/{h['train']['n']}, "
            f"calibration {h['calibration']['k']}/{h['calibration']['n']}, test {t['k']}/{t['n']}  "
            f"{time.perf_counter() - t0:.1f} s")
        check_against_stored(res, data["comparison_rows"]["mean_pooled"])
        say("the fit reproduces comparison_rows.mean_pooled: same test count, C and confusion matrix")
        a.out.mkdir(parents=True, exist_ok=True)
        path = a.out / HEAD_NAME
        save_head(path, head)
        block = block_for(path, res, head, rows, mean, features_sha)
    except (RuntimeError, ValueError, FileNotFoundError) as e:
        print(f"fit_mean_head: {e}", file=sys.stderr)
        return 1
    add_block(a.results, data, block)
    say(f"wrote {path} ({block['bytes']} bytes, sha256 {block['sha256'][:12]}) and the mean_pooled_head block of "
        f"{a.results}: recomputed from the file {block['test']['k']}/{block['test']['n']}, "
        f"{block['differing_from_fit']} differing from the fit")
    return 0


if __name__ == "__main__":
    sys.exit(main())
