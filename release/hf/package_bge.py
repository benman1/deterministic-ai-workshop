"""Package model B as one model (task 2.2 of docs/hf_release_plan.md): bge-small-en-v1.5 with the fitted 8-way
logistic head, saved as one SentenceTransformer whose modules are Transformer, Pooling (CLS), Normalize and
Dense(384 to 8, identity activation, with a bias).

    python package_bge.py build --out DIR     # assemble the four modules, put the head in Dense, save
    python package_bge.py check --dir DIR     # fresh process: SentenceTransformer(DIR), compare with the fitting script

`build` and `check` are two commands so that `check` runs in a process that has never seen the model object `build`
made. The head is `release/hf/bge/head.safetensors` (task 1.2): `coef` (8 x 384) and `intercept` (8) of a
LogisticRegression fitted on the L2-normalised CLS embeddings, so `Dense(x) = x @ coef.T + intercept` is exactly the
decision function of the fitting script and nothing needs folding. The temperature fitted in task 1.2 is not folded in
either: the output is the raw decision function, and a card tells a reader to divide by the temperature before a
softmax. The reference logits are `embeddings @ coef.T + intercept` from `release/hf/bge/features.npz`, the reference
labels are `test_predictions.json`.

`check` runs the 200 test messages twice: one message at a time and in batches of 32 (the sentence-transformers
default). It compares the Dense weights with the head file bit for bit, every encoder tensor with the Hub checkpoint
bit for bit, probes the limits a card states (empty message, text past 256 tokens) and scans every saved text file for a
local path or a token-shaped string. Every progress line is flushed.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "qwen"))

import extract_features as ef  # noqa: E402  (check_data: the rows file against its manifest row)
import meridian as m  # noqa: E402  (ROUTES, ROUTE_ID, hardware)
import train_router as tr  # noqa: E402  (REPO, REVISION, MAX_LENGTH, load_rows, check_rows)
import verify_sources  # noqa: E402  (sha256_of)

ROUTES = m.ROUTES
REPO, REVISION, MAX_LENGTH = tr.REPO, tr.REVISION, tr.MAX_LENGTH
EMBED_DIM = 384
TOL = 1e-3                  # task 2.2: model logits against the reference logits, as in task 2.1
FLOOR_GB = 1.0              # the 133 MB model twice (Hub cache and the saved copy), and some room
BATCH_SIZE = 32             # the sentence-transformers default
EVERY = 20
MODULES = ["Transformer", "Pooling", "Normalize", "Dense"]
LOAD_CALL = "SentenceTransformer(<dir>)"
OUTPUT_NOTE = "raw logits (the decision function); divide by temperature before softmax"
BUFFERS = {"embeddings.position_ids"}   # a non-persistent buffer: transformers 4.57.6 does not save it
LEAK_SUFFIXES = {".json", ".md", ".jinja", ".txt"}
LEAK_SKIP = {"vocab.txt"}
LEAK_PATTERNS = {"local path": re.compile(r"/Users/|/root/|/home/"), "token": re.compile(r"hf_[A-Za-z0-9]{30,}"),
                 "token variable": re.compile(r"HF_TOKEN")}
SOURCES = HERE / "sources"
BGE = HERE / "bge"
ROWS_PATH = SOURCES / "meridian_triage.jsonl"
MANIFEST_PATH = SOURCES / "MANIFEST.md"
FEATURES_PATH = BGE / "features.npz"
HEAD_PATH = BGE / "head.safetensors"
PREDICTIONS_PATH = BGE / "test_predictions.json"
SUMMARY_PATH = BGE / "package_check.json"
DEFAULT_OUT = ROOT / ".hf-bundle" / "model-bge"
CHECKPOINT_FILE = "model.safetensors"


# ---- the head and the reference ------------------------------------------------------------------------------

def read_head(path: Path) -> dict:
    """`coef` (8 x d), `intercept` (8), `temperature` and `routes` of a head file, after the consistency checks.

    Raises FileNotFoundError for a missing file and ValueError naming the first defect."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"head file not found: {path}")
    from safetensors import safe_open

    with safe_open(str(path), framework="numpy") as f:
        meta = f.metadata() or {}
        arrays = {k: f.get_tensor(k) for k in f.keys()}
    for name in ("coef", "intercept", "temperature"):
        if name not in arrays:
            raise ValueError(f"{path.name} has no array {name}")
    coef, intercept, temperature = arrays["coef"], arrays["intercept"], arrays["temperature"]
    if coef.ndim != 2 or coef.shape[0] != len(ROUTES) or intercept.shape != (len(ROUTES),):
        raise ValueError(f"{path.name}: coef has shape {coef.shape} and intercept {intercept.shape}; "
                         f"expected ({len(ROUTES)}, d) and ({len(ROUTES)},)")
    if not (np.isfinite(coef).all() and np.isfinite(intercept).all()):
        raise ValueError(f"{path.name}: coef or intercept has NaN or infinite values")
    if temperature.shape != (1,) or not (np.isfinite(temperature).all() and temperature[0] > 0):
        raise ValueError(f"{path.name}: temperature must be one positive finite number")
    routes = [r for r in meta.get("routes", "").split(",") if r]
    if routes != ROUTES:
        raise ValueError(f"{path.name}: routes {routes} differ from meridian.ROUTES {ROUTES}")
    return {"coef": coef, "intercept": intercept, "temperature": float(temperature[0]), "routes": routes}


def reference_logits(embeddings, coef, intercept) -> np.ndarray:
    """What the fitting script computes: the decision function on the normalised embeddings, in float64."""
    return (np.asarray(embeddings, np.float64) @ np.asarray(coef, np.float64).T
            + np.asarray(intercept, np.float64))


def test_rows(rows: list[dict], predictions: list[dict]):
    """(the test rows in order, the stored predictions as route ids). The stored predictions must be exactly the
    test rows, in order."""
    test = [r for r in rows if r["split"] == "test"]
    if [r["id"] for r in test] != [p["id"] for p in predictions]:
        raise ValueError(f"the ids of the stored predictions are not the ids of the {len(test)} test rows, in order")
    unknown = [p for p in predictions if p["pred"] not in m.ROUTE_ID]
    if unknown:
        raise ValueError(f"unknown route {unknown[0]['pred']!r} in the stored prediction for {unknown[0]['id']}")
    return test, np.array([m.ROUTE_ID[p["pred"]] for p in predictions])


def check_disk(free_bytes: int, floor_gb: float = FLOOR_GB) -> None:
    if free_bytes < floor_gb * 1024 ** 3:
        raise RuntimeError(f"{free_bytes / 1024 ** 3:.2f} GB free, under the floor of {floor_gb:g} GB; "
                           f"free space or write a blocker, do not delete anything unlisted")


def free_bytes_at(path: Path) -> int:
    """Free bytes on the filesystem that holds `path` (or the nearest parent that exists)."""
    p = Path(path).resolve()
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free


# ---- the model --------------------------------------------------------------------------------------------------

def load_transformer():
    """The Transformer module for the pinned bge-small revision: the encoder and its tokenizer, max length 256."""
    from sentence_transformers import models

    pin = {"revision": REVISION}
    return models.Transformer(REPO, max_seq_length=MAX_LENGTH, model_args=pin, tokenizer_args=pin, config_args=pin)


def assemble(word, coef, intercept):
    """Transformer `word`, CLS pooling, L2 normalisation, then Dense(d to 8) holding the head, as one model.

    Raises ValueError before anything is built when the head does not fit the encoder's hidden size."""
    import torch
    from sentence_transformers import SentenceTransformer, models

    coef, intercept = np.asarray(coef, np.float32), np.asarray(intercept, np.float32)
    dim = word.get_word_embedding_dimension()
    if coef.shape != (len(ROUTES), dim) or intercept.shape != (len(ROUTES),):
        raise ValueError(f"the head has {coef.shape[-1]} features (coef {coef.shape}, intercept {intercept.shape}) "
                         f"but the encoder's hidden size is {dim}")
    pooling = models.Pooling(dim, pooling_mode="cls")
    dense = models.Dense(dim, len(ROUTES), bias=True, activation_function=torch.nn.Identity(),
                         init_weight=torch.from_numpy(coef.copy()), init_bias=torch.from_numpy(intercept.copy()))
    model = SentenceTransformer(modules=[word, pooling, models.Normalize(), dense])
    return model.eval()


def save_model(model, out: Path) -> list[str]:
    """Save into an empty `out` without the auto-generated card, and drop the empty directories the Hub cannot hold.

    Returns the relative paths of the saved files, sorted. Raises ValueError for a directory that is not empty."""
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty; refusing to write into it")
    model.save(str(out), create_model_card=False)
    for p in sorted(out.rglob("*"), reverse=True):
        if p.is_dir() and not any(p.iterdir()):
            p.rmdir()
    return sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())


def dense_config(directory: Path) -> dict:
    """The saved Dense layer's settings, read from the file the loader reads."""
    directory = Path(directory)
    entry = next(e for e in json.loads((directory / "modules.json").read_text()) if e["type"].endswith(".Dense"))
    cfg = json.loads((directory / entry["path"] / "config.json").read_text())
    return {"in_features": cfg["in_features"], "out_features": cfg["out_features"], "bias": cfg["bias"],
            "activation": cfg["activation_function"], "path": entry["path"]}


def check_saved_head(directory: Path, coef, intercept) -> None:
    """The saved Dense layer holds `coef` and `intercept` exactly (every float32 bit). Raises RuntimeError if not."""
    from safetensors.numpy import load_file

    directory = Path(directory)
    path = directory / dense_config(directory)["path"] / "model.safetensors"
    saved = load_file(str(path))
    want = {"linear.weight": np.asarray(coef, np.float32), "linear.bias": np.asarray(intercept, np.float32)}
    for name, array in want.items():
        got = saved.get(name)
        if got is None or got.shape != array.shape or not np.array_equal(got, array):
            raise RuntimeError(f"the Dense layer in {path} does not hold the head file's {name} exactly")


def compare_encoder(saved_file: Path, hub_file: Path, buffers=BUFFERS) -> dict:
    """Every encoder tensor of the saved model equals the Hub checkpoint's, whole and exactly.

    A tensor in `buffers` that only the Hub file holds is allowed if it is a plain range (a position-ids buffer).
    Returns {"tensors": n, "max_abs_diff": 0.0, "ignored_buffers": [...]}; raises RuntimeError on any other
    difference."""
    from safetensors import safe_open

    with safe_open(str(saved_file), framework="numpy") as s, safe_open(str(hub_file), framework="numpy") as h:
        saved_keys, hub_keys = set(s.keys()), set(h.keys())
        ignored = sorted(k for k in hub_keys - saved_keys if k in buffers)
        for k in ignored:
            t = h.get_tensor(k)
            if not np.array_equal(t.ravel(), np.arange(t.size)):
                raise RuntimeError(f"buffer {k} of the Hub checkpoint is not a plain range, so it cannot be ignored")
        only_saved, only_hub = sorted(saved_keys - hub_keys), sorted(hub_keys - saved_keys - set(ignored))
        if only_saved or only_hub:
            raise RuntimeError(f"tensors only in the saved file: {only_saved}; only in the Hub checkpoint: {only_hub}")
        for k in sorted(saved_keys):
            a, b = s.get_tensor(k), h.get_tensor(k)
            if a.shape != b.shape or a.dtype != b.dtype or not np.array_equal(a, b):
                raise RuntimeError(f"tensor {k} differs between the saved file and the Hub checkpoint")
    return {"tensors": len(saved_keys), "max_abs_diff": 0.0, "ignored_buffers": ignored}


# ---- the two checks and the limits probe -----------------------------------------------------------------------

def _encode(model, texts, batch_size):
    return np.asarray(model.encode(list(texts), batch_size=batch_size, show_progress_bar=False,
                                   convert_to_numpy=True), np.float64)


def _summarise(logits, ref, pred, seconds: float, extra: dict) -> dict:
    diff = np.abs(logits - ref)
    wrong = np.flatnonzero(logits.argmax(1) != pred)
    return {"n": int(len(ref)), "max_abs_diff": float(diff.max()), "disagreements": int(len(wrong)),
            "disagree_at": [int(i) for i in wrong], "tolerance": TOL,
            "seconds": seconds, "seconds_per_message": seconds / len(ref), **extra}


def _check_lengths(texts, ref, pred) -> int:
    n = len(texts)
    if len(ref) != n or len(pred) != n:
        raise ValueError(f"{n} texts but {len(ref)} reference logit rows and {len(pred)} reference labels")
    return n


def run_single(model, texts, ref, pred, *, say, every: int = EVERY) -> dict:
    """The packaged model on each message alone, against the reference logits and labels.

    One flushed line per `every` messages (count, time, largest logit difference so far, disagreements so far)."""
    n = _check_lengths(texts, ref, pred)
    ref, pred = np.asarray(ref, np.float64), np.asarray(pred)
    logits = np.zeros_like(ref)
    t0 = time.perf_counter()
    for i, text in enumerate(texts, 1):
        logits[i - 1] = _encode(model, [text], 1)[0]
        if i % every == 0 or i == n:
            part = slice(0, i)
            say(f"single {i:4d}/{n}  {time.perf_counter() - t0:7.1f} s  max|logit diff| "
                f"{np.abs(logits[part] - ref[part]).max():.2e}  "
                f"disagreements {int((logits[part].argmax(1) != pred[part]).sum())}")
    return _summarise(logits, ref, pred, time.perf_counter() - t0, {"mode": "one message per call", "batch_size": 1})


def run_batched(model, texts, ref, pred, *, say, batch_size: int = BATCH_SIZE) -> dict:
    """The packaged model on batches of `batch_size` (the last one may be short), one flushed line per batch."""
    n = _check_lengths(texts, ref, pred)
    ref, pred = np.asarray(ref, np.float64), np.asarray(pred)
    logits = np.zeros_like(ref)
    t0 = time.perf_counter()
    for start in range(0, n, batch_size):
        batch = list(texts[start:start + batch_size])
        logits[start:start + len(batch)] = _encode(model, batch, batch_size)
        done = start + len(batch)
        part = slice(0, done)
        say(f"batch  {done:4d}/{n}  {time.perf_counter() - t0:7.1f} s  max|logit diff| "
            f"{np.abs(logits[part] - ref[part]).max():.2e}  "
            f"disagreements {int((logits[part].argmax(1) != pred[part]).sum())}")
    return _summarise(logits, ref, pred, time.perf_counter() - t0,
                      {"mode": f"batches of {batch_size}", "batch_size": batch_size})


def probe_limits(model) -> dict:
    """The facts a card states as limits: what an empty message does, and whether text past the length limit counts."""
    empty = _encode(model, [""], 1)[0]
    finite = bool(np.isfinite(empty).all())
    words = " ".join(["delay"] * 300)  # 300 word pieces, over the limit of 256
    a, b = _encode(model, [words], 1)[0], _encode(model, [words + " refund luggage visa"], 1)[0]
    diff = float(np.abs(a - b).max())
    return {"max_seq_length": int(model.max_seq_length),
            "empty_message": {"finite": finite, "label": ROUTES[int(empty.argmax())] if finite else None,
                              "note": "an empty string is encoded from the two special tokens alone"},
            "text_past_the_limit": {"words": 300, "max_abs_diff": diff, "ignored": diff == 0.0,
                                    "note": "three words appended after the 300th are compared with the same text without them"}}


def find_leaks(directory: Path) -> list[dict]:
    """Text files under `directory` that hold a local path, a token variable or a token-shaped string."""
    found = []
    for p in sorted(x for x in Path(directory).rglob("*") if x.is_file()):
        if p.suffix not in LEAK_SUFFIXES or p.name in LEAK_SKIP:
            continue
        text = p.read_text(errors="replace")
        for name, pattern in LEAK_PATTERNS.items():
            if pattern.search(text):
                found.append({"path": p.relative_to(directory).as_posix(), "pattern": name})
    return found


def file_inventory(directory: Path) -> list[dict]:
    """Every file under `directory`: relative path, size and SHA-256, sorted by path."""
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"directory not found: {directory}")
    return [{"path": p.relative_to(directory).as_posix(), "bytes": p.stat().st_size,
             "sha256": verify_sources.sha256_of(p)}
            for p in sorted(x for x in directory.rglob("*") if x.is_file())]


# ---- command line --------------------------------------------------------------------------------------------------

def _fail(message: str) -> int:
    print(f"package_bge: {message}", file=sys.stderr, flush=True)
    return 1


def say(line: str) -> None:
    print(line, flush=True)


def load_inputs(a) -> dict:
    """Everything both commands need, after the guards: the data against its manifest row, the features against
    the rows, the head file, and the stored predictions against the head and the features."""
    ef.check_data(a.rows, a.manifest)
    rows = tr.load_rows(a.rows, None)
    tr.check_rows(rows)
    head = read_head(a.head)
    if head["coef"].shape[1] != EMBED_DIM:
        raise ValueError(f"the head has {head['coef'].shape[1]} features, bge-small gives {EMBED_DIM} "
                         f"(expected coef (8, {EMBED_DIM}))")
    if not Path(a.features).is_file():
        raise FileNotFoundError(f"features file not found: {a.features}")
    with np.load(a.features, allow_pickle=False) as z:
        ids, emb = z["ids"].tolist(), z["embeddings"].copy()
    if ids != [r["id"] for r in rows]:
        raise ValueError("the ids of the saved features are not the ids of the rows, in order")
    if emb.shape != (len(rows), EMBED_DIM) or not np.isfinite(emb).all():
        raise ValueError(f"the saved features have shape {emb.shape} (expected ({len(rows)}, {EMBED_DIM})) "
                         f"or hold NaN or infinite values")
    predictions = json.loads(Path(a.predictions).read_text())
    test, pred = test_rows(rows, predictions)
    position = {r["id"]: i for i, r in enumerate(rows)}
    ref = reference_logits(emb[[position[r["id"]] for r in test]], head["coef"], head["intercept"])
    differ = int((ref.argmax(1) != pred).sum())
    if differ:
        raise ValueError(f"the head file does not reproduce the stored predictions: {differ} of {len(pred)} differ")
    truth = np.array([m.ROUTE_ID[r["label"]] for r in test])
    return {"rows": rows, "test": test, "pred": pred, "ref": ref, "head": head,
            "correct": int((ref.argmax(1) == truth).sum())}


def build(a) -> int:
    try:
        data = load_inputs(a)
        out = Path(a.out)
        check_disk(free_bytes_at(out), a.min_free_gb)
        if out.exists() and any(out.iterdir()):
            return _fail(f"{out} is not empty; refusing to write into it")
    except (ValueError, RuntimeError, FileNotFoundError, json.JSONDecodeError) as e:
        return _fail(str(e))
    import sentence_transformers
    import torch
    import transformers

    say(f"build: pid {os.getpid()}, torch {torch.__version__}, transformers {transformers.__version__}, "
        f"sentence-transformers {sentence_transformers.__version__}; free disk {free_bytes_at(out) / 1024 ** 3:.2f} GB "
        f"(floor {a.min_free_gb:g}); head {Path(a.head).name} sha256 {verify_sources.sha256_of(Path(a.head))[:16]}")
    t0 = time.perf_counter()
    model = assemble(load_transformer(), data["head"]["coef"], data["head"]["intercept"])
    say(f"build: assembled {[type(x).__name__ for x in model]} from {REPO}@{REVISION[:8]} in "
        f"{time.perf_counter() - t0:.1f} s ({sum(p.numel() for p in model.parameters())} parameters, "
        f"output dimension {model.get_sentence_embedding_dimension()}, max_seq_length {model.max_seq_length})")
    files = save_model(model, out)
    say(f"build: saved {len(files)} files in {out}; free disk now {free_bytes_at(out) / 1024 ** 3:.2f} GB")
    for f in files:
        say(f"build:   {f}  {(out / f).stat().st_size} bytes")
    leaks = find_leaks(out)
    if leaks:
        return _fail(f"the saved files hold a local path or a token: {leaks}")
    return 0


def check(a) -> int:
    try:
        data = load_inputs(a)
        directory = Path(a.dir)
        if not (directory / "modules.json").is_file():
            return _fail(f"{directory} has no modules.json; run `build` first, or check the path")
        summary_path = Path(a.summary)
    except (ValueError, RuntimeError, FileNotFoundError, json.JSONDecodeError) as e:
        return _fail(str(e))
    import sentence_transformers
    import torch
    import transformers
    from sentence_transformers import SentenceTransformer

    say(f"check: pid {os.getpid()}, torch {torch.__version__}, transformers {transformers.__version__}, "
        f"sentence-transformers {sentence_transformers.__version__}, {torch.get_num_threads()} threads, {m.hardware()}")
    say(f"check: reference = embeddings @ coef.T + intercept of {Path(a.head).name} on the saved features; "
        f"{len(data['test'])} test messages, the reference gets {data['correct']} right")
    t0 = time.perf_counter()
    model = SentenceTransformer(str(directory)).eval()
    load = {"call": LOAD_CALL, "seconds": time.perf_counter() - t0, "modules": [type(x).__name__ for x in model],
            "dtype": str(next(model.parameters()).dtype), "device": str(model.device)}
    dense = dense_config(directory)
    config = {"output_dimension": model.get_sentence_embedding_dimension(), "max_seq_length": int(model.max_seq_length),
              "pooling": model[1].get_pooling_mode_str(),
              "dense": {k: v for k, v in dense.items() if k != "path"}}
    n_params = sum(p.numel() for p in model.parameters())
    say(f"check: loaded with {LOAD_CALL} in {load['seconds']:.1f} s; modules {load['modules']}, dtype {load['dtype']}, "
        f"device {load['device']}, {n_params} parameters, output dimension {config['output_dimension']}, "
        f"pooling {config['pooling']}, max_seq_length {config['max_seq_length']}")
    problems = []
    if load["modules"] != MODULES:
        problems.append(f"modules are {load['modules']}, not {MODULES}")
    if load["dtype"] != "torch.float32":
        problems.append(f"the default load gives {load['dtype']}, not torch.float32")
    if config["output_dimension"] != len(ROUTES) or config["pooling"] != "cls" or config["max_seq_length"] != MAX_LENGTH:
        problems.append(f"config is {config}")
    if not (dense["bias"] and dense["activation"] == "torch.nn.modules.linear.Identity"):
        problems.append(f"the Dense layer is {dense}")
    if problems:
        return _fail("; ".join(problems))

    try:
        check_saved_head(directory, data["head"]["coef"], data["head"]["intercept"])
        say("check: the saved Dense weight and bias equal coef and intercept of the head file exactly")
        checkpoint = a.checkpoint or __import__("huggingface_hub").hf_hub_download(
            REPO, CHECKPOINT_FILE, revision=REVISION)
        t1 = time.perf_counter()
        encoder = compare_encoder(directory / CHECKPOINT_FILE, checkpoint)
        say(f"check: {encoder['tensors']} encoder tensors equal the Hub checkpoint exactly (every value); "
            f"ignored buffers {encoder['ignored_buffers']}  {time.perf_counter() - t1:.1f} s")
        leaks = find_leaks(directory)
        if leaks:
            return _fail(f"the saved files hold a local path or a token: {leaks}")
        texts = [r["text"] for r in data["test"]]
        single = run_single(model, texts, data["ref"], data["pred"], say=say)
        batched = run_batched(model, texts, data["ref"], data["pred"], say=say, batch_size=a.batch_size)
        limits = probe_limits(model)
    except (RuntimeError, ValueError) as e:
        return _fail(str(e))

    say(f"check: one message at a time: {single['disagreements']} label disagreements of {single['n']}, largest logit "
        f"difference {single['max_abs_diff']:.2e} (limit {TOL:g}), {single['seconds_per_message'] * 1000:.1f} ms per message")
    say(f"check: batches of {a.batch_size}: {batched['disagreements']} label disagreements of {batched['n']}, "
        f"largest logit difference {batched['max_abs_diff']:.2e} (limit {TOL:g})")
    for name, r in (("one message at a time", single), ("batches", batched)):
        if r["disagreements"] or not r["max_abs_diff"] < TOL:
            return _fail(f"{name}: {r['disagreements']} label disagreements, largest logit difference "
                         f"{r['max_abs_diff']:.3g} (limit {TOL:g}); positions {r['disagree_at'][:10]}")
    say(f"check: limits: empty message gives finite logits {limits['empty_message']['finite']} and the label "
        f"{limits['empty_message']['label']}; text past {limits['max_seq_length']} tokens changes the logits by "
        f"{limits['text_past_the_limit']['max_abs_diff']:g}")
    inventory = file_inventory(directory)
    say(f"check: label disagreements 0 of {single['n']} (one message at a time), 0 of {batched['n']} "
        f"(batches of {a.batch_size}); {len(inventory)} files, {sum(f['bytes'] for f in inventory)} bytes in {directory}")
    summary = {
        "task": "2.2 of docs/hf_release_plan.md",
        "date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "machine": m.hardware(),
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "torch": torch.__version__,
                     "transformers": transformers.__version__, "sentence-transformers": sentence_transformers.__version__,
                     "threads": torch.get_num_threads()},
        "model": {"repo": REPO, "revision": REVISION, "dtype": "float32"},
        "data": {"file": "release/hf/sources/meridian_triage.jsonl", "sha256": verify_sources.sha256_of(Path(a.rows))},
        "features": {"file": "release/hf/bge/features.npz", "sha256": verify_sources.sha256_of(Path(a.features))},
        "head": {"file": "release/hf/bge/head.safetensors", "sha256": verify_sources.sha256_of(Path(a.head)),
                 "temperature": data["head"]["temperature"], "output": OUTPUT_NOTE},
        "reference": {"description": "embeddings @ coef.T + intercept from the saved features and head.safetensors; "
                                     "labels from test_predictions.json", "n": len(data["pred"]),
                      "correct_of_200": data["correct"]},
        "load": load, "config": config, "parameters": n_params,
        "dense_equals_head_file": True,
        "encoder_vs_hub_checkpoint": encoder,
        "single": single, "batched": batched, "limits": limits, "leaks": leaks,
        "files": inventory,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    say(f"check: wrote {summary_path}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--rows", type=Path, default=ROWS_PATH)
    shared.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    shared.add_argument("--features", type=Path, default=FEATURES_PATH)
    shared.add_argument("--head", type=Path, default=HEAD_PATH)
    shared.add_argument("--predictions", type=Path, default=PREDICTIONS_PATH)
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", parents=[shared], help="save the packaged model")
    b.add_argument("--out", type=Path, default=DEFAULT_OUT)
    b.add_argument("--min-free-gb", type=float, default=FLOOR_GB)
    c = sub.add_parser("check", parents=[shared], help="load the saved model in this process and compare")
    c.add_argument("--dir", type=Path, default=DEFAULT_OUT)
    c.add_argument("--summary", type=Path, default=SUMMARY_PATH)
    c.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    c.add_argument("--checkpoint", type=Path, default=None, help="the Hub checkpoint file (default: download or cache)")
    a = ap.parse_args(argv)
    return build(a) if a.command == "build" else check(a)


if __name__ == "__main__":
    sys.exit(main())
