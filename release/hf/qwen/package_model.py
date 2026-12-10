"""Package model A as one model (task 2.1 of docs/hf_release_plan.md): Qwen3.5-0.8B-Base with the fitted
8-way head in its `score` layer, saved so that a single `AutoModelForSequenceClassification.from_pretrained(<dir>)`
loads it.

    python package_model.py build --out DIR     # load the class, fold the head into `score`, save the model and tokenizer
    python package_model.py check --dir DIR     # fresh process: load DIR, compare with the fitting script on the 200 test messages

`build` and `check` are two commands so that `check` runs in a process that has never seen the model object `build`
made. The head is `release/hf/qwen/head.safetensors` (task 1.7): `coef` fitted on features divided by `sigma`, no
intercept, no centring. `score` has no bias in `Qwen3_5ForSequenceClassification`, so the weight put in it is
`coef / sigma` and `score(last)` equals the scaled decision function of the fitting script. The reference logits are
`(last / sigma) @ coef.T` from the saved features, and the reference labels are `test_predictions.json`.

`check` runs the 200 test messages twice: one message at a time (the way the features were extracted) and in padded
batches of 4 (possible because `build` sets `pad_token_id` to 248044, the tokenizer's pad token, in the text config;
without it the class accepts a batch of one). It also compares every language-model and vision-tower tensor of the
loaded model, in full, with the Hub checkpoint. Only the Python standard library, numpy, torch, transformers,
safetensors and huggingface_hub are needed, so both commands run on Hetzner with /root/p38-scratch/.venv
(`python -I package_model.py ...`). Every progress line is flushed.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import shutil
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

import extract_features as ef  # noqa: E402  (check_data, load_rows, validate_features, check_weights, resources)
import meridian as m  # noqa: E402  (ROUTES, ROUTE_ID)
import verify_sources  # noqa: E402  (sha256_of)

ROUTES = m.ROUTES
PAD_ID = 248044             # the tokenizer's pad token `<|endoftext|>`; the plan sets it as pad_token_id of the text config
TOL = 1e-3                  # task 2.1: model logits against the reference logits
FLOOR_GB = 5.5              # task 2.1: Hub cache 1.75 GB plus a 3.41 GB float32 save, and some room
BATCH_SIZE = 4
EVERY = 20
SOURCES = HF / "sources"
ROWS_PATH = SOURCES / "meridian_triage.jsonl"
MANIFEST_PATH = SOURCES / "MANIFEST.md"
FEATURES_PATH = SOURCES / "qwen_features.npz"
HEAD_PATH = HERE / "head.safetensors"
PREDICTIONS_PATH = HERE / "test_predictions.json"
SUMMARY_PATH = HERE / "package_check.json"
DEFAULT_OUT = ROOT / ".hf-bundle" / "model-qwen"
WHOLE = 10 ** 12            # `rows` for check_weights: every row of every matrix
PREFIXES = ("model.language_model.", "model.visual.")
LOAD_CALL = "AutoModelForSequenceClassification.from_pretrained(<dir>)"


# ---- the head and the reference ------------------------------------------------------------------------------

def read_head(path: Path) -> dict:
    """`coef` (8 x d), `sigma` (d), `temperature` and `routes` of a head file, after the consistency checks.

    Raises FileNotFoundError for a missing file and ValueError naming the first defect."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"head file not found: {path}")
    from safetensors import safe_open

    with safe_open(str(path), framework="numpy") as f:
        meta = f.metadata() or {}
        arrays = {k: f.get_tensor(k) for k in f.keys()}
    for name in ("coef", "sigma", "temperature"):
        if name not in arrays:
            raise ValueError(f"{path.name} has no array {name}")
    coef, sigma, temperature = arrays["coef"], arrays["sigma"], arrays["temperature"]
    if coef.ndim != 2 or coef.shape[0] != len(ROUTES) or sigma.shape != (coef.shape[1],):
        raise ValueError(f"{path.name}: coef has shape {coef.shape} and sigma {sigma.shape}; "
                         f"expected ({len(ROUTES)}, d) and (d,)")
    if not np.isfinite(coef).all():
        raise ValueError(f"{path.name}: coef has NaN or infinite values")
    if not (np.isfinite(sigma).all() and (sigma > 0).all()):
        raise ValueError(f"{path.name}: sigma must be positive and finite")
    if temperature.shape != (1,) or not (np.isfinite(temperature).all() and temperature[0] > 0):
        raise ValueError(f"{path.name}: temperature must be one positive finite number")
    routes = [r for r in meta.get("routes", "").split(",") if r]
    if routes != ROUTES:
        raise ValueError(f"{path.name}: routes {routes} differ from meridian.ROUTES {ROUTES}")
    return {"coef": coef, "sigma": sigma, "temperature": float(temperature[0]), "routes": routes}


def score_weight(coef, sigma) -> np.ndarray:
    """The weight of a bias-free `score` layer that sees the raw `last` vector: `coef / sigma`, in float32."""
    coef, sigma = np.asarray(coef, np.float64), np.asarray(sigma, np.float64)
    if coef.ndim != 2 or sigma.shape != (coef.shape[1],):
        raise ValueError(f"coef has shape {coef.shape} and sigma {sigma.shape}; expected (k, d) and (d,)")
    if not (np.isfinite(sigma).all() and (sigma > 0).all()):
        raise ValueError("sigma must be positive and finite")
    with np.errstate(over="ignore"):
        w = (coef / sigma).astype(np.float32)
    if not np.isfinite(w).all():
        raise ValueError("coef / sigma is not finite in float32")
    return w


def reference_logits(last, coef, sigma) -> np.ndarray:
    """What the fitting script computes: the decision function on features divided by sigma, no intercept."""
    return (np.asarray(last, np.float64) / np.asarray(sigma, np.float64)) @ np.asarray(coef, np.float64).T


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

def apply_head(model, tok, weight, routes: list[str], pad_id: int = PAD_ID) -> None:
    """Put the head in `model.score`, the pad token in the text config and the route names in the labels.

    Raises ValueError before anything changes when the weight has the wrong shape or the tokenizer's pad token is
    not the planned one."""
    import torch

    if tok.pad_token_id != pad_id:
        raise ValueError(f"the tokenizer's pad token id is {tok.pad_token_id}, the plan sets {pad_id}")
    w = np.asarray(weight, np.float32)
    want = tuple(model.score.weight.shape)
    if w.shape != want:
        raise ValueError(f"the score weight has shape {w.shape}, the model's score layer is {want}")
    if len(routes) != want[0]:
        raise ValueError(f"{len(routes)} routes for {want[0]} labels")
    with torch.no_grad():
        model.score.weight.copy_(torch.from_numpy(w))
    model.config.text_config.pad_token_id = pad_id
    model.config.id2label = dict(enumerate(routes))
    model.config.label2id = {r: i for i, r in enumerate(routes)}
    if not torch.equal(model.score.weight.detach().cpu(), torch.from_numpy(w)):
        raise RuntimeError("the score layer does not hold the folded weight after copying it")


def load_for_build(routes: list[str]):
    """(tokenizer, model): the pinned Qwen3.5-0.8B-Base in float32 with a new 8-way `score` layer."""
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForSequenceClassification

    tok = AutoTokenizer.from_pretrained(ef.REPO, revision=ef.REVISION)
    model = Qwen3_5ForSequenceClassification.from_pretrained(
        ef.REPO, revision=ef.REVISION, num_labels=len(routes), dtype=torch.float32,
        id2label=dict(enumerate(routes)), label2id={r: i for i, r in enumerate(routes)}).eval()
    return tok, model


# ---- the two checks ----------------------------------------------------------------------------------------------

def _summarise(logits, ref, pred, seconds: float, extra: dict) -> dict:
    diff = np.abs(logits - ref)
    wrong = np.flatnonzero(logits.argmax(1) != pred)
    return {"n": int(len(ref)), "max_abs_diff": float(diff.max()), "disagreements": int(len(wrong)),
            "disagree_at": [int(i) for i in wrong],
            "argmax_differs_from_reference": int((logits.argmax(1) != ref.argmax(1)).sum()),
            "tolerance": TOL, "seconds": seconds, "seconds_per_message": seconds / len(ref), **extra}


def _stop_if_starved(res: dict, count: int) -> None:
    if res["avail_mb"] < ef.AVAIL_FLOOR_MB:
        raise RuntimeError(f"stop at message {count}: available memory {res['avail_mb']:.0f} MB is under the "
                           f"floor of {ef.AVAIL_FLOOR_MB:.0f} MB")


def _check_lengths(texts, ref, pred) -> int:
    n = len(texts)
    if len(ref) != n or len(pred) != n:
        raise ValueError(f"{n} texts but {len(ref)} reference logit rows and {len(pred)} reference labels")
    return n


def run_single(model, tok, texts, ref, pred, *, say, every: int = EVERY, resources=ef.read_resources) -> dict:
    """The packaged model on each message alone, against the reference logits and labels.

    One flushed line per `every` messages (count, time, largest logit difference so far, label disagreements so far,
    available memory). Raises RuntimeError when available memory falls under the floor."""
    import torch

    n = _check_lengths(texts, ref, pred)
    ref, pred = np.asarray(ref, np.float64), np.asarray(pred)
    logits = np.zeros_like(ref)
    min_avail, max_anon = float("inf"), 0.0
    t0 = time.perf_counter()
    for i, text in enumerate(texts, 1):
        ids = tok(text, return_tensors="pt")["input_ids"]
        with torch.inference_mode():
            logits[i - 1] = model(input_ids=ids).logits[0].float().cpu().numpy()
        res = resources()
        _stop_if_starved(res, i)
        min_avail, max_anon = min(min_avail, res["avail_mb"]), max(max_anon, res["anon_mb"])
        if i % every == 0 or i == n:
            part = slice(0, i)
            wrong = int((logits[part].argmax(1) != pred[part]).sum())
            say(f"single {i:4d}/{n}  {time.perf_counter() - t0:7.1f} s  max|logit diff| "
                f"{np.abs(logits[part] - ref[part]).max():.2e}  disagreements {wrong}  avail {res['avail_mb']:.0f} MB")
    seconds = time.perf_counter() - t0
    return _summarise(logits, ref, pred, seconds, {
        "mode": "one message per forward pass",
        "min_available_mb": min_avail if np.isfinite(min_avail) else None, "max_anonymous_mb": max_anon})


def run_batched(model, tok, texts, ref, pred, *, say, batch_size: int = BATCH_SIZE, every: int = EVERY,
                resources=ef.read_resources) -> dict:
    """The packaged model on padded batches (tokenizer default: right padding). Needs `pad_token_id` in the config."""
    import torch

    if model.config.get_text_config().pad_token_id is None:
        raise ValueError("the config has no pad_token_id, so the class accepts a batch of one only")
    n = _check_lengths(texts, ref, pred)
    ref, pred = np.asarray(ref, np.float64), np.asarray(pred)
    logits = np.zeros_like(ref)
    t0, done, printed = time.perf_counter(), 0, 0
    for start in range(0, n, batch_size):
        batch = list(texts[start:start + batch_size])
        enc = tok(batch, return_tensors="pt", padding=True)
        with torch.inference_mode():
            logits[start:start + len(batch)] = model(**enc).logits.float().cpu().numpy()
        done += len(batch)
        res = resources()
        _stop_if_starved(res, done)
        if done // every > printed // every or done == n:
            printed = done
            part = slice(0, done)
            wrong = int((logits[part].argmax(1) != pred[part]).sum())
            say(f"batch  {done:4d}/{n}  {time.perf_counter() - t0:7.1f} s  max|logit diff| "
                f"{np.abs(logits[part] - ref[part]).max():.2e}  disagreements {wrong}  avail {res['avail_mb']:.0f} MB")
    seconds = time.perf_counter() - t0
    return _summarise(logits, ref, pred, seconds, {"mode": f"padded batches of {batch_size}", "batch_size": batch_size})


def compare_with_checkpoint(model, checkpoint_path, prefixes=PREFIXES) -> dict:
    """Every tensor of the loaded model under each prefix equals the Hub checkpoint's, whole and exactly.

    Returns {prefix: {"tensors": n, "max_abs_diff": 0.0}}; raises RuntimeError naming the first tensor that differs."""
    out = {}
    for prefix in prefixes:
        n, worst = ef.check_weights(model, checkpoint_path, rows=WHOLE, tol=0.0, prefix=prefix)
        out[prefix] = {"tensors": n, "max_abs_diff": worst}
    return out


def file_inventory(directory: Path) -> list[dict]:
    """Every file under `directory`: relative path, size and SHA-256, sorted by path."""
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"directory not found: {directory}")
    out = []
    for p in sorted(x for x in directory.rglob("*") if x.is_file()):
        h = hashlib.sha256()
        with p.open("rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        out.append({"path": p.relative_to(directory).as_posix(), "bytes": p.stat().st_size, "sha256": h.hexdigest()})
    return out


# ---- command line --------------------------------------------------------------------------------------------------

def _fail(message: str) -> int:
    print(f"package_model: {message}", file=sys.stderr, flush=True)
    return 1


def say(line: str) -> None:
    print(line, flush=True)


def load_inputs(a) -> dict:
    """Everything both commands need, after the guards: the data against its manifest row, the features against
    the rows, the head file, and the stored predictions against the head and the features."""
    ef.check_data(a.rows, a.manifest)
    rows = ef.load_rows(a.rows)
    problems = ef.validate_features(a.features, rows)
    if problems:
        raise ValueError("the saved features are not usable: " + "; ".join(problems))
    head = read_head(a.head)
    if head["coef"].shape[1] != ef.HIDDEN:
        raise ValueError(f"the head has {head['coef'].shape[1]} features, the model's hidden size is {ef.HIDDEN} "
                         f"(expected coef (8, {ef.HIDDEN}))")
    with np.load(a.features, allow_pickle=False) as z:
        last = z["last"].copy()
    predictions = json.loads(Path(a.predictions).read_text())
    test, pred = test_rows(rows, predictions)
    position = {r["id"]: i for i, r in enumerate(rows)}
    ref = reference_logits(last[[position[r["id"]] for r in test]], head["coef"], head["sigma"])
    differ = int((ref.argmax(1) != pred).sum())
    if differ:
        raise ValueError(f"the head file does not reproduce the stored predictions: {differ} of {len(pred)} differ")
    truth = np.array([m.ROUTE_ID[r["label"]] for r in test])
    return {"rows": rows, "test": test, "pred": pred, "ref": ref, "head": head, "truth": truth,
            "correct": int((ref.argmax(1) == truth).sum())}


def build(a) -> int:
    try:
        data = load_inputs(a)
        check_disk(free_bytes_at(a.out), a.min_free_gb)
        out = Path(a.out)
        if out.exists() and any(out.iterdir()):
            return _fail(f"{out} is not empty; refusing to write into it")
    except (ValueError, RuntimeError, FileNotFoundError, json.JSONDecodeError) as e:
        return _fail(str(e))
    import torch
    import transformers

    free0 = free_bytes_at(out)
    say(f"build: pid {os.getpid()}, torch {torch.__version__}, transformers {transformers.__version__}, "
        f"{ef.machine_description()}; free disk {free0 / 1024 ** 3:.2f} GB (floor {a.min_free_gb:g}); "
        f"head {a.head.name} sha256 {verify_sources.sha256_of(a.head)[:16]}")
    t0 = time.perf_counter()
    tok, model = load_for_build(data["head"]["routes"])
    say(f"build: loaded {ef.REPO}@{ef.REVISION[:8]} in float32 in {time.perf_counter() - t0:.1f} s "
        f"({sum(p.numel() for p in model.parameters())} parameters with the new score layer)")
    weight = score_weight(data["head"]["coef"], data["head"]["sigma"])
    apply_head(model, tok, weight, data["head"]["routes"])
    say(f"build: score.weight set to coef / sigma {weight.shape} float32 (largest |value| {np.abs(weight).max():.3g}); "
        f"text_config.pad_token_id {model.config.text_config.pad_token_id}")
    out.mkdir(parents=True, exist_ok=True)
    t1 = time.perf_counter()
    model.save_pretrained(out)
    tok.save_pretrained(out)
    files = sorted(p for p in out.rglob("*") if p.is_file())
    say(f"build: saved {len(files)} files, {sum(p.stat().st_size for p in files) / 1e9:.2f} GB in {out} "
        f"in {time.perf_counter() - t1:.1f} s; free disk now {free_bytes_at(out) / 1024 ** 3:.2f} GB")
    for p in files:
        say(f"build:   {p.relative_to(out).as_posix()}  {p.stat().st_size} bytes")
    return 0


def check(a) -> int:
    try:
        data = load_inputs(a)
        directory = Path(a.dir)
        if not (directory / "config.json").is_file():
            return _fail(f"{directory} has no config.json; run `build` first, or check the path")
        summary_path = Path(a.summary)
    except (ValueError, RuntimeError, FileNotFoundError, json.JSONDecodeError) as e:
        return _fail(str(e))
    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    res = ef.read_resources()
    say(f"check: pid {os.getpid()}, torch {torch.__version__}, transformers {transformers.__version__}, "
        f"{torch.get_num_threads()} threads, {ef.machine_description()}; available {res['avail_mb']:.0f} MB")
    say(f"check: reference = scaled decision function of {a.head.name} on the saved features; "
        f"{len(data['test'])} test messages, the reference gets {data['correct']} right")
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(directory)
    model, info = AutoModelForSequenceClassification.from_pretrained(directory, output_loading_info=True)
    model.eval()
    load = {"call": LOAD_CALL, "dtype": str(model.dtype), "seconds": time.perf_counter() - t0,
            "missing_keys": sorted(info.get("missing_keys", [])), "unexpected_keys": sorted(info.get("unexpected_keys", [])),
            "mismatched_keys": [str(x) for x in info.get("mismatched_keys", [])]}
    cfg = model.config
    config = {"architectures": cfg.architectures, "pad_token_id": cfg.get_text_config().pad_token_id,
              "id2label": {str(k): v for k, v in cfg.id2label.items()}, "num_labels": cfg.num_labels,
              "dtype": str(getattr(cfg, "dtype", None))}
    n_params = sum(p.numel() for p in model.parameters())
    say(f"check: loaded with {LOAD_CALL} in {load['seconds']:.1f} s; dtype {load['dtype']}, {n_params} parameters, "
        f"architectures {config['architectures']}, pad_token_id {config['pad_token_id']}; "
        f"missing {load['missing_keys']} unexpected {load['unexpected_keys']} mismatched {load['mismatched_keys']}")
    problems = []
    if load["missing_keys"] or load["unexpected_keys"] or load["mismatched_keys"]:
        problems.append("loading reported missing, unexpected or mismatched keys")
    if load["dtype"] != "torch.float32":
        problems.append(f"the default load gives {load['dtype']}, not torch.float32")
    if config["architectures"] != ["Qwen3_5ForSequenceClassification"]:
        problems.append(f"architectures is {config['architectures']}")
    if config["pad_token_id"] != PAD_ID:
        problems.append(f"pad_token_id is {config['pad_token_id']}, not {PAD_ID}")
    if [cfg.id2label[i] for i in range(len(ROUTES))] != ROUTES:
        problems.append("id2label is not the route list")
    if problems:
        return _fail("; ".join(problems))

    try:
        checkpoint = a.checkpoint or __import__("huggingface_hub").hf_hub_download(
            ef.REPO, ef.CHECKPOINT_FILE, revision=ef.REVISION)
        t1 = time.perf_counter()
        weights = compare_with_checkpoint(model, checkpoint)
        say("check: tensors equal the Hub checkpoint exactly (every row): " + ", ".join(
            f"{v['tensors']} under {k}* (max abs difference {v['max_abs_diff']:g})" for k, v in weights.items())
            + f"  {time.perf_counter() - t1:.1f} s")
        expected = np.asarray(model.score.weight.detach().float().cpu().numpy())
        want = score_weight(data["head"]["coef"], data["head"]["sigma"])
        if not np.array_equal(expected, want):
            return _fail("score.weight of the loaded model is not coef / sigma of the head file")
        say("check: score.weight of the loaded model equals coef / sigma of the head file exactly")
        texts = [r["text"] for r in data["test"]]
        single = run_single(model, tok, texts, data["ref"], data["pred"], say=say)
        batched = run_batched(model, tok, texts, data["ref"], data["pred"], say=say, batch_size=a.batch_size)
        end = ef.read_resources()
    except (RuntimeError, ValueError) as e:
        return _fail(str(e))

    say(f"check: one message at a time: {single['disagreements']} label disagreements of {single['n']}, largest logit "
        f"difference {single['max_abs_diff']:.2e} (limit {TOL:g}), {single['seconds_per_message']:.3f} s per message")
    say(f"check: padded batches of {a.batch_size}: {batched['disagreements']} label disagreements of {batched['n']}, "
        f"largest logit difference {batched['max_abs_diff']:.2e} (limit {TOL:g})")
    for name, r in (("one message at a time", single), ("padded batches", batched)):
        if r["disagreements"] or not r["max_abs_diff"] < TOL:
            return _fail(f"{name}: {r['disagreements']} label disagreements, largest logit difference "
                         f"{r['max_abs_diff']:.3g} (limit {TOL:g}); positions {r['disagree_at'][:10]}")
    inventory = file_inventory(directory)
    say(f"check: label disagreements 0 of {single['n']} (one message at a time), 0 of {batched['n']} "
        f"(padded batches of {a.batch_size}); {len(inventory)} files, {sum(f['bytes'] for f in inventory)} bytes in {directory}")
    summary = {
        "task": "2.1 of docs/hf_release_plan.md",
        "date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "machine": ef.machine_description(),
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "torch": torch.__version__,
                     "transformers": transformers.__version__, "threads": torch.get_num_threads()},
        "model": {"repo": ef.REPO, "revision": ef.REVISION, "dtype": "float32", "batch_note": "pad_token_id set in the text config"},
        "data": {"file": "release/hf/sources/meridian_triage.jsonl", "sha256": verify_sources.sha256_of(a.rows)},
        "features": {"file": "release/hf/sources/qwen_features.npz", "sha256": verify_sources.sha256_of(a.features)},
        "head": {"file": "release/hf/qwen/head.safetensors", "sha256": hashlib.sha256(Path(a.head).read_bytes()).hexdigest(),
                 "temperature": data["head"]["temperature"], "score_weight": "coef / sigma, float32, no bias"},
        "reference": {"description": "(last / sigma) @ coef.T from the saved features and head.safetensors; labels from "
                                     "test_predictions.json", "n": len(data["pred"]), "correct_of_200": data["correct"]},
        "load": load, "config": config, "parameters": n_params,
        "weights_vs_hub_checkpoint": weights,
        "single": single, "batched": batched,
        "memory": {"vm_hwm_mb": end["peak_mb"], "available_mb_at_end": end["avail_mb"]},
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
