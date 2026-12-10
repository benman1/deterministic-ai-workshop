"""Qwen3-Embedding-0.6B comparison row for the bge-small model (task 1.9 of docs/hf_release_plan.md).

    .venv/bin/python release/hf/embedding_comparison.py [--rows P] [--manifest P] [--features P] [--results P]
        [--reembed]

Why: the cards say where the bge-small head ranks. A larger embedding model is the obvious question from a
reader ("would a bigger encoder do better?"), so this measures one on the same 1,200 messages, the same splits and
the same head procedure as task 1.2. It is a comparison row only. Whether to publish it was decided before the run
(plan task 1.9), so the result cannot select the release.

Steps, in order (each stops the run with a message and exit 1; nothing is written until the last step):
  1. Read results.json (written by train_router.py) and check the data against MANIFEST.md and against the data
     hash in results.json. A changed file or a results.json for other data stops the run.
  2. If the saved features exist, check them row by row against the messages and against the model revision and the
     data hash stored inside them (a mismatch needs --reembed). Otherwise embed the 1,200 messages with
     Qwen/Qwen3-Embedding-0.6B at a pinned revision, float32, last-token pooling, L2-normalised, no instruction
     prefix, max length 256, one flushed line per 100 messages, and save them to release/hf/sources/.
  3. Time one message per call (batch of 1) over the first 100 test messages for this model and for bge-small
     in the same process, so the latency figures share one machine, one thread count and one method.
  4. Fit the head with train_router.fit_and_score (C from {0.1, 1, 10, 100} on the 200 calibration messages,
     temperature on calibration, test scored once), and add the row as `comparison_rows["qwen3_embedding_0.6b"]` of
     release/hf/bge/results.json. A rerun replaces only that key.

Order: train_router.py rewrites results.json from nothing, so run this after it (and after cv_router.py and
baselines.py; any order among those three works). The features file is not byte-identical between runs (a zip
holds timestamps), so its hash is recorded in the row and in MANIFEST.md when it is first written.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import cv_router  # noqa: E402  (load_features, read_results)
import meridian as m  # noqa: E402  (time_calls, hardware, encode)
import train_router as tr  # noqa: E402  (load_rows, check_rows, fit_and_score)

REPO = "Qwen/Qwen3-Embedding-0.6B"
REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"  # reported by the Hub on 2026-12-09, equal to the cached snapshot
PARAMETERS = 595776512                                   # `safetensors.total` on the Hub, equal to the loaded model
MAX_LENGTH = 256
LICENCE = ("Apache-2.0 (`license: apache-2.0` in the model's README frontmatter and the `license:apache-2.0` Hub "
           "tag, read 2026-12-09)")
ROW_KEY = "qwen3_embedding_0.6b"
SOURCE_SCRIPT = "release/hf/embedding_comparison.py"
LATENCY_N, LATENCY_WARMUP, EMBED_BATCH = 100, 3, 16
SOURCES = HERE / "sources"
FEATURES_PATH = SOURCES / "qwen3_embedding_features.npz"
RESULTS_PATH = HERE / "bge" / "results.json"
DATA_FILE = "release/hf/sources/meridian_triage.jsonl"


# ---- encoders: the only code that loads a model ----------------------------------------------

class QwenEncoder:
    """Qwen3-Embedding-0.6B through sentence-transformers: Transformer, last-token Pooling, Normalize."""

    def __init__(self):
        import torch
        from sentence_transformers import SentenceTransformer

        t0 = time.perf_counter()
        self.model = SentenceTransformer(REPO, revision=REVISION, device="cpu", model_kwargs={"dtype": torch.float32})
        self.model.max_seq_length = MAX_LENGTH
        dtype = next(self.model.parameters()).dtype
        if dtype != torch.float32:
            raise RuntimeError(f"the model loaded as {dtype}, expected float32 (bf16 matrix multiplication is slow here)")
        n = sum(p.numel() for p in self.model.parameters())
        if n != PARAMETERS:
            raise RuntimeError(f"the model has {n} parameters, expected {PARAMETERS}")
        print(f"model loaded in {time.perf_counter() - t0:.1f} s (revision {REVISION[:8]}, "
              f"pooling {self.model[1].get_pooling_mode_str()}, {n:,} parameters, float32)", flush=True)

    def encode(self, texts, batch_size: int = EMBED_BATCH) -> np.ndarray:
        return self.model.encode(list(texts), batch_size=batch_size, convert_to_numpy=True,
                                 show_progress_bar=False).astype(np.float32)

    def longest_message_tokens(self, texts) -> int:
        return max(len(self.model.tokenizer(t)["input_ids"]) for t in texts)


class BgeEncoder:
    """bge-small-en-v1.5 at the revision of task 1.2, for the latency reference only."""

    def __init__(self):
        from transformers import AutoModel, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(tr.REPO, revision=tr.REVISION)
        self.mod = AutoModel.from_pretrained(tr.REPO, revision=tr.REVISION).eval()

    def encode(self, texts, batch_size: int = EMBED_BATCH) -> np.ndarray:
        return m.encode("bge-small", list(texts), batch_size=batch_size, max_length=tr.MAX_LENGTH,
                        _loaded=(self.tok, self.mod))


def make_encoders():
    return QwenEncoder(), BgeEncoder()


# ---- embedding and timing --------------------------------------------------------------------

def embed(encoder, texts: list[str], chunk: int = 100, batch_size: int = EMBED_BATCH, log=None) -> np.ndarray:
    """Embed `texts` chunk by chunk, with one log line per chunk. Raises ValueError on NaN or a wrong row count."""
    if not texts:
        raise ValueError("no messages to embed")
    log = log or (lambda s: print(s, flush=True))
    out, t0 = [], time.perf_counter()
    for i in range(0, len(texts), chunk):
        part = texts[i : i + chunk]
        X = np.asarray(encoder.encode(part, batch_size=batch_size), dtype=np.float32)
        if len(X) != len(part):
            raise ValueError(f"a chunk of {len(part)} messages came back as {len(X)} vector(s)")
        if np.isnan(X).any():
            raise ValueError(f"the encoder returned NaN for messages {i} to {i + len(part) - 1}")
        out.append(X)
        done = i + len(part)
        elapsed = time.perf_counter() - t0
        log(f"embedded {done:5d}/{len(texts)}  {elapsed:7.1f} s  {elapsed / done:.3f} s per message  "
            f"mean norm {np.linalg.norm(X, axis=1).mean():.4f}")
    return np.concatenate(out)


def measure_latency(fn, texts: list[str], n: int = LATENCY_N, warmup: int = LATENCY_WARMUP, log=None,
                    label: str = "") -> dict:
    """Wall-clock milliseconds per call of `fn(text)` over the first `n` texts, one text per call.

    Uses meridian.time_calls (median and 95th percentile). Prints one line per 10 timed calls."""
    if len(texts) < n:
        raise ValueError(f"latency needs {n} messages, got {len(texts)}")
    log = log or (lambda s: print(s, flush=True))
    seen, ms = [0], []
    tag = f" {label}" if label else ""

    def timed(text):
        t = time.perf_counter()
        fn(text)
        dt = (time.perf_counter() - t) * 1000
        seen[0] += 1
        if seen[0] > warmup:
            ms.append(dt)
            if len(ms) % 10 == 0:
                log(f"latency{tag} {len(ms):3d}/{n}  last {dt:7.1f} ms  median so far {float(np.median(ms)):7.1f} ms")

    out = m.time_calls(timed, list(texts[:n]), warmup=warmup)
    return {**out, "batch_size": 1, "warmup": warmup, "unit": "milliseconds per message, one message per call",
            "messages": f"first {n} test messages"}


# ---- features file ---------------------------------------------------------------------------

def save_features(path: Path, rows: list[dict], X: np.ndarray, revision: str, data_sha256: str) -> None:
    """ids, embeddings, the model revision and the data hash, in one npz (no pickle). Atomic."""
    X = np.asarray(X, dtype=np.float32)
    if X.shape[0] != len(rows):
        raise ValueError(f"{len(rows)} messages but {X.shape[0]} vectors")
    if np.isnan(X).any():
        raise ValueError("features contain NaN")
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as fh:
            np.savez(fh, ids=np.array([r["id"] for r in rows]), embeddings=X, revision=np.array(revision),
                     data_sha256=np.array(data_sha256))
        os.replace(tmp, path)
        path.chmod(0o644)
    finally:
        tmp.unlink(missing_ok=True)


def load_features(path: Path, rows: list[dict], revision: str, data_sha256: str) -> np.ndarray:
    """The saved embeddings, checked row by row and against the model revision and the data hash."""
    X = cv_router.load_features(path, rows)
    z = np.load(path, allow_pickle=False)
    for key in ("revision", "data_sha256"):
        if key not in z.files:
            raise ValueError(f"{path} does not record its {key}; rerun with --reembed")
    got = str(z["revision"])
    if got != revision:
        raise ValueError(f"features were made with revision {got!r}, this run pins {revision!r}; rerun with --reembed")
    if str(z["data_sha256"]) != data_sha256:
        raise ValueError("features were made for different data (the hash differs); rerun with --reembed")
    return X


# ---- the row ---------------------------------------------------------------------------------

def build_row(rows: list[dict], X: np.ndarray, latency: dict, reference_latency: dict, meta: dict,
              expected: dict | None = None) -> dict:
    """Fit the head on `X` with the procedure of task 1.2 and return the comparison row."""
    res, _ = tr.fit_and_score(rows, X, expected)
    return {
        "id": "qwen3_embedding_0.6b_head",
        "task": "1.9 of docs/hf_release_plan.md",
        "what": "Qwen3-Embedding-0.6B, frozen, with a logistic head fitted by the procedure of task 1.2 on the same "
                "splits as the bge-small head",
        "published": False,
        "decision": "Comparison row only. Decided before the run (plan task 1.9) that it is not published, so the "
                    "result cannot select the release.",
        "source_script": SOURCE_SCRIPT,
        "model": {
            "repo": REPO, "revision": REVISION, "licence": LICENCE, "parameters": PARAMETERS,
            "dtype": "float32", "dtype_note": "the bf16 checkpoint upcast on load; bf16 matrix multiplication is slow "
                                              "on this CPU", "pooling": "last token",
            "pooling_detail": "the `<|endoftext|>` token the tokenizer appends to every message",
            "normalized": True, "max_length": MAX_LENGTH, "dimensions": int(X.shape[1]),
            "longest_message_tokens": meta.get("longest_message_tokens"),
            "query_instruction": "None. The message is embedded as it is, with no instruction prefix, as for the "
                                 "bge-small head. The model card suggests an instruction for retrieval queries; none "
                                 "was tried, so no variant was chosen on the test messages.",
        },
        "data": {**meta["data"], "split_sizes": res["split_sizes"]},
        "head": res["head"],
        "test": res["test"],
        "calibration_quality": res["calibration_quality"],
        "bootstrap": res["bootstrap"],
        "latency": latency,
        "reference_model": f"{tr.REPO} at {tr.REVISION}, timed in the same process by the same method",
        "reference_latency": reference_latency,
        "features": meta["features"],
        "machine": meta["machine"],
        "threads": meta["threads"],
        "versions": meta["versions"],
        "date": meta["date"],
    }


def add_comparison_row(path: Path, key: str, row: dict) -> None:
    """Set `comparison_rows[key]` in results.json and keep every other key. A rerun replaces only `key`.
    Written to a temporary file first, so a failure leaves the original untouched."""
    path = Path(path)
    data = cv_router.read_results(path)
    if not isinstance(data, dict):
        raise ValueError(f"{path} holds a JSON {type(data).__name__}, expected an object")
    rows = data.setdefault("comparison_rows", {})
    if not isinstance(rows, dict):
        raise ValueError(f"comparison_rows in {path} is a {type(rows).__name__}, expected an object")
    rows[key] = row
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


# ---- main ------------------------------------------------------------------------------------

def _versions() -> dict:
    try:
        st = importlib.metadata.version("sentence-transformers")
    except importlib.metadata.PackageNotFoundError:
        st = "not installed"
    return {**tr._versions(), "sentence-transformers": st}


def _relative(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return Path(path).name


def main(argv=None, make_encoders=make_encoders) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rows", type=Path, default=tr.ROWS_PATH)
    ap.add_argument("--manifest", type=Path, default=tr.MANIFEST_PATH)
    ap.add_argument("--features", type=Path, default=FEATURES_PATH)
    ap.add_argument("--results", type=Path, default=RESULTS_PATH)
    ap.add_argument("--reembed", action="store_true", help="embed again even if saved features exist")
    a = ap.parse_args(argv)
    say = lambda s: print(s, flush=True)  # noqa: E731
    try:
        try:
            results = cv_router.read_results(a.results)
        except FileNotFoundError as e:
            raise FileNotFoundError(f"{e}; run release/hf/train_router.py first") from e
        rows = tr.load_rows(a.rows, a.manifest)
        tr.check_rows(rows)
        sha = hashlib.sha256(Path(a.rows).read_bytes()).hexdigest()
        if results.get("data", {}).get("sha256") != sha:
            raise ValueError(f"{a.results} was written for different data (its sha256 differs from {a.rows})")
        texts = [r["text"] for r in rows]
        test_texts = [r["text"] for r in rows if r["split"] == "test"]
        reuse = Path(a.features).exists() and not a.reembed
        X = load_features(a.features, rows, REVISION, sha) if reuse else None
        qwen, bge = make_encoders()
        if reuse:
            say(f"reusing {len(X)} saved features from {a.features} (revision {REVISION[:8]})")
        else:
            X = embed(qwen, texts, log=say)
            save_features(a.features, rows, X, REVISION, sha)
            say(f"saved features to {a.features}")
        longest = qwen.longest_message_tokens(texts) if hasattr(qwen, "longest_message_tokens") else None
        latency = measure_latency(lambda t: qwen.encode([t], batch_size=1), test_texts, log=say, label="qwen3-embedding")
        reference = measure_latency(lambda t: bge.encode([t], batch_size=1), test_texts, log=say, label="bge-small")
        import torch

        meta = {"data": {"file": DATA_FILE, "sha256": sha},
                "features": {"file": _relative(a.features), "sha256": hashlib.sha256(Path(a.features).read_bytes()).hexdigest()},
                "machine": m.hardware(), "threads": int(torch.get_num_threads()), "versions": _versions(),
                "date": datetime.now(timezone.utc).replace(microsecond=0).isoformat(), "longest_message_tokens": longest}
        row = build_row(rows, X, latency, reference, meta)
        add_comparison_row(a.results, ROW_KEY, row)
    except (RuntimeError, ValueError, OSError) as e:
        print(f"embedding_comparison: {e}", file=sys.stderr)
        return 1
    t, head = row["test"], row["head"]
    say(f"test {t['k']}/{t['n']} = {t['accuracy']:.3f}  Wilson {t['wilson'][0]:.3f} to {t['wilson'][1]:.3f}  "
        f"cluster {t['cluster_ci'][0]:.3f} to {t['cluster_ci'][1]:.3f}  macro-F1 {t['macro_f1']:.3f}  "
        f"C={head['C']}  T={head['temperature']:.3f}")
    say(f"latency median {latency['median_ms']:.1f} ms (p95 {latency['p95_ms']:.1f}) against bge-small "
        f"{reference['median_ms']:.1f} ms (p95 {reference['p95_ms']:.1f}), batch of 1, {meta['threads']} threads")
    return 0


if __name__ == "__main__":
    sys.exit(main())
