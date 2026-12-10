"""Latency of the two packaged models (task 2.7 of docs/hf_release_plan.md).

    python latency.py measure --model {bge,qwen} --tag TAG [--dir DIR] [--threads 4] [--n 100] [--out FILE]
    python latency.py merge --results results.json --record FILE [FILE ...]

`measure` loads the packaged model from its upload folder, the way a reader does, and times one message per call
(batch of 1) at a fixed thread count: 3 untimed warm-up calls, then 100 timed calls on every second test message.
A call takes text in and returns logits, so it includes tokenisation, the forward pass and the head, and excludes the
model load and the argmax. It prints one flushed line per 10 messages (count, running median and p95, last time, label
disagreements so far) and writes a record with the 100 raw times beside the summary. It stops without writing when
the model's labels differ from the stored test predictions on any timed message, because then the folder is not the
packaged model.

`merge` copies the summary of each record, keyed by its tag, into the `latency_ms` block of a `results.json` and
leaves every other key alone. A record made on other data than the one the results file names is refused. Run it
after `fit_head.py`, `baselines.py` and `score_quantized.py`, because `fit_head.py` writes `results.json` from nothing.

The percentile is numpy's linear interpolation, the same as `meridian.time_calls`. The script needs numpy and, for
`measure`, torch and the library that loads the model (sentence-transformers for bge, transformers for qwen). It runs
unchanged on this Mac and on Hetzner.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE / "qwen"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import extract_features as ef  # noqa: E402  (check_data, load_rows)
import meridian as m  # noqa: E402  (ROUTE_ID, hardware)
import verify_sources  # noqa: E402  (sha256_of)

TASK = "2.7 of docs/hf_release_plan.md"
N_MESSAGES = 100
WARMUP = 3
EVERY = 10
THREADS = 4
SELECTION = "every second test message (positions 0, 2, ..., 198 of the 200 in file order)"
SCOPE = "text in, logits out: tokenisation, the forward pass and the head; no model load, no argmax"
PERCENTILE = "numpy.percentile, linear interpolation"
TAG = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
ROWS_PATH = HERE / "sources" / "meridian_triage.jsonl"
MANIFEST_PATH = HERE / "sources" / "MANIFEST.md"
MODELS = {
    "bge": {"dir": ROOT / ".hf-bundle" / "model-bge", "predictions": HERE / "bge" / "test_predictions.json",
            "out_dir": HERE / "bge"},
    "qwen": {"dir": ROOT / ".hf-bundle" / "model-qwen", "predictions": HERE / "qwen" / "test_predictions.json",
             "out_dir": HERE / "qwen"},
}
REQUIRED = ("tag", "machine", "threads", "dtype", "batch_size", "messages", "median", "p95", "data_sha256")
KEPT = ("machine", "threads", "dtype", "batch_size", "messages", "warmup", "selection", "scope", "percentile",
        "median", "p95", "mean", "min", "max", "disagreements", "load_average", "versions", "date", "source")


# ---- the numbers ---------------------------------------------------------------------------------------------

def summarise(ms) -> dict:
    """Median, p95, mean, min and max of per-call milliseconds. Raises ValueError on an empty list, a value that is
    not finite or a time that is not positive."""
    a = np.asarray(list(ms), dtype=float)
    if a.size == 0:
        raise ValueError("no timings to summarise")
    if not np.isfinite(a).all():
        raise ValueError("a timing is not a finite number")
    if (a <= 0).any():
        raise ValueError("a timing is zero or negative")
    return {"median": float(np.median(a)), "p95": float(np.percentile(a, 95)), "mean": float(a.mean()),
            "min": float(a.min()), "max": float(a.max())}


def pick_messages(test_rows: list[dict], n: int = N_MESSAGES) -> list[dict]:
    """`n` of the test rows, evenly spread: every `len // n`-th row from the first, in file order."""
    rows = list(test_rows)
    stray = [r for r in rows if r.get("split") != "test"]
    if stray:
        raise ValueError(f"pick_messages takes test rows only; {stray[0].get('id')} is in split {stray[0].get('split')!r}")
    if not 1 <= n <= len(rows):
        raise ValueError(f"the number of messages must be between 1 and {len(rows)}, got {n}")
    return rows[:: len(rows) // n][:n]


def time_each(fn, texts, *, say, expected=None, every: int = EVERY, warmup: int = WARMUP,
              clock=time.perf_counter) -> dict:
    """Time `fn(text)` for each text, one call at a time, after `warmup` untimed calls on the first texts.

    `fn` returns the logits of one message. Prints one line per `every` messages and one for the last message.
    Returns {"ms": per-call milliseconds, "logits": (n, k) array, "wrong": calls whose argmax differs from
    `expected`}."""
    texts = list(texts)
    n = len(texts)
    if n == 0:
        raise ValueError("no messages to time")
    if warmup > n:
        raise ValueError(f"a warm-up of {warmup} calls needs at least {warmup} messages, got {n}")
    if expected is not None and len(expected) != n:
        raise ValueError(f"{n} messages but {len(expected)} expected labels")
    for text in texts[:warmup]:
        fn(text)
    ms, logits, wrong = [], [], 0
    for i, text in enumerate(texts, 1):
        t0 = clock()
        out = fn(text)
        last = (clock() - t0) * 1000.0
        ms.append(last)
        vec = np.asarray(out, dtype=float).reshape(-1)
        logits.append(vec)
        if expected is not None and int(vec.argmax()) != int(expected[i - 1]):
            wrong += 1
        if i % every == 0 or i == n:
            s = summarise(ms)
            tail = f"  disagreements {wrong}" if expected is not None else ""
            say(f"latency {i:4d}/{n}  median {s['median']:.1f} ms  p95 {s['p95']:.1f} ms  last {last:.1f} ms{tail}")
    return {"ms": ms, "logits": np.vstack(logits), "wrong": wrong}


def set_threads(n: int) -> int:
    """Set torch's intra-op threads to `n` and return the count torch reports."""
    if n < 1:
        raise ValueError(f"threads must be at least 1, got {n}")
    cores = os.cpu_count() or 1
    if n > cores:
        raise RuntimeError(f"asked for {n} threads but this machine has {cores} logical cores")
    import torch

    torch.set_num_threads(n)
    got = torch.get_num_threads()
    if got != n:
        raise RuntimeError(f"asked for {n} threads, torch reports {got}")
    return got


# ---- the models ----------------------------------------------------------------------------------------------

def load_model(kind: str, directory: Path):
    """(fn, info): `fn(text)` returns the logits of one message from the model in `directory`, loaded with the call a
    card shows. `info` holds the parameter dtype and the library versions."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch

    versions = {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__}
    if kind == "bge":
        import sentence_transformers
        import transformers
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(str(directory), device="cpu")
        versions.update({"transformers": transformers.__version__,
                         "sentence-transformers": sentence_transformers.__version__})

        def fn(text):
            return model.encode([text], batch_size=1, show_progress_bar=False, convert_to_numpy=True)[0]
    elif kind == "qwen":
        import transformers
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(directory)
        model = AutoModelForSequenceClassification.from_pretrained(directory)
        model.eval()
        versions["transformers"] = transformers.__version__

        def fn(text):
            ids = tok(text, return_tensors="pt")["input_ids"]
            with torch.inference_mode():
                return model(input_ids=ids).logits[0].float().cpu().numpy()
    else:
        raise ValueError(f"model must be one of {', '.join(MODELS)}, got {kind!r}")
    dtype = str(next(model.parameters()).dtype).replace("torch.", "")
    return fn, {"dtype": dtype, "versions": versions}


# ---- the record ----------------------------------------------------------------------------------------------

def build_record(ms, *, model: str, tag: str, machine: str, threads: int, dtype: str, wrong: int, load: dict,
                 versions: dict, data_sha: str, warmup: int, date: str) -> dict:
    """The record `measure` writes. Raises RuntimeError when any timed message got a different label from the
    stored prediction."""
    if model not in MODELS:
        raise ValueError(f"model must be one of {', '.join(MODELS)}, got {model!r}")
    if not TAG.match(str(tag)):
        raise ValueError(f"tag must be a lowercase word of up to 40 letters, digits or underscores, got {tag!r}")
    ms = list(ms)
    if wrong:
        raise RuntimeError(f"{wrong} of {len(ms)} timed messages got a different label from the stored prediction: "
                           f"the model in the folder is not the packaged model")
    return {"task": TASK, "date": date, "model": model, "tag": tag, "machine": machine, "threads": threads,
            "dtype": dtype, "batch_size": 1, "messages": len(ms), "warmup": warmup, "selection": SELECTION,
            "scope": SCOPE, "percentile": PERCENTILE, **summarise(ms), "disagreements": 0, "load_average": load,
            "versions": versions, "data_sha256": data_sha, "ms": ms}


def check_record(rec: dict, data_sha: str) -> None:
    """Raise ValueError unless the record is complete, consistent and made on the data the results file names."""
    if not isinstance(rec, dict):
        raise ValueError("a record is a JSON object")
    for key in REQUIRED:
        if key not in rec:
            raise ValueError(f"the record has no '{key}'")
    tag = rec["tag"]
    if not TAG.match(str(tag)):
        raise ValueError(f"tag must be a lowercase word of up to 40 letters, digits or underscores, got {tag!r}")
    if rec["data_sha256"] != data_sha:
        raise ValueError(f"the record for '{tag}' was made on data with sha256 {str(rec['data_sha256'])[:12]}, "
                         f"but results.json names data with sha256 {data_sha[:12]}")
    if isinstance(rec["threads"], bool) or not isinstance(rec["threads"], int) or rec["threads"] < 1:
        raise ValueError(f"the record for '{tag}' has threads {rec['threads']!r}; expected an integer of at least 1")
    if rec["batch_size"] != 1:
        raise ValueError(f"the record for '{tag}' has batch_size {rec['batch_size']!r}; task 2.7 times batches of 1")
    if isinstance(rec["messages"], bool) or not isinstance(rec["messages"], int) or rec["messages"] < 1:
        raise ValueError(f"the record for '{tag}' has messages {rec['messages']!r}")
    for key in ("median", "p95"):
        v = rec[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
            raise ValueError(f"the record for '{tag}' has {key} {v!r}; expected a positive number of milliseconds")
    if rec["p95"] < rec["median"]:
        raise ValueError(f"the record for '{tag}' has p95 {rec['p95']} under the median {rec['median']}")


def _write_json(path: Path, obj: dict) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)


def merge_records(results_path: Path, records: list[dict]) -> dict:
    """Put the summary of each record into `latency_ms[tag]` of the results file. Returns the new `latency_ms`.
    Nothing is written when any record is refused."""
    results_path = Path(results_path)
    if not results_path.is_file():
        raise FileNotFoundError(f"results file not found: {results_path}")
    if not records:
        raise ValueError("no records to merge")
    results = json.loads(results_path.read_text())
    try:
        data_sha = results["data"]["sha256"]
    except (KeyError, TypeError):
        raise ValueError(f"{results_path.name} has no data.sha256 to check the records against") from None
    for rec in records:
        check_record(rec, data_sha)
    block = dict(results.get("latency_ms", {}))
    for rec in records:
        block[rec["tag"]] = {k: rec[k] for k in KEPT if k in rec}
    results["latency_ms"] = block
    _write_json(results_path, results)
    return block


# ---- command line --------------------------------------------------------------------------------------------

def say(line: str) -> None:
    print(line, flush=True)


def _fail(message: str) -> int:
    print(f"error: {message}", file=sys.stderr, flush=True)
    return 1


def _rel(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return path.name


def _expected_labels(test: list[dict], predictions: list[dict], picked: list[dict]) -> list[int]:
    if [r["id"] for r in test] != [p["id"] for p in predictions]:
        raise ValueError(f"the ids of the stored predictions are not the ids of the {len(test)} test rows, in order")
    unknown = [p for p in predictions if p["pred"] not in m.ROUTE_ID]
    if unknown:
        raise ValueError(f"unknown route {unknown[0]['pred']!r} in the stored prediction for {unknown[0]['id']}")
    by_id = {p["id"]: m.ROUTE_ID[p["pred"]] for p in predictions}
    return [by_id[r["id"]] for r in picked]


def measure(a) -> int:
    cfg = MODELS[a.model]
    directory = Path(a.dir) if a.dir else cfg["dir"]
    out = Path(a.out) if a.out else cfg["out_dir"] / f"latency_{a.tag}.json"
    try:
        if not TAG.match(a.tag):
            raise ValueError(f"tag must be a lowercase word of up to 40 letters, digits or underscores, got {a.tag!r}")
        if not directory.is_dir():
            raise FileNotFoundError(f"model folder not found: {directory}")
        ef.check_data(a.rows, a.manifest)
        rows = ef.load_rows(a.rows)
        test = [r for r in rows if r["split"] == "test"]
        predictions_path = Path(a.predictions) if a.predictions else cfg["predictions"]
        if not predictions_path.is_file():
            raise FileNotFoundError(f"stored predictions not found: {predictions_path}")
        predictions = json.loads(predictions_path.read_text())
        picked = pick_messages(test, a.n)
        expected = _expected_labels(test, predictions, picked)
        data_sha = verify_sources.sha256_of(Path(a.rows))
        threads = set_threads(a.threads)
        machine = m.hardware()
        say(f"latency: model {a.model}, tag {a.tag}, {machine}, {threads} threads, python {platform.python_version()}, "
            f"load average {os.getloadavg()[0]:.2f}")
        t0 = time.perf_counter()
        fn, info = load_model(a.model, directory)
        say(f"latency: loaded in {time.perf_counter() - t0:.1f} s, dtype {info['dtype']}; "
            f"{a.warmup} warm-up calls, then {len(picked)} timed calls, batch of 1, one line per {a.every}")
        load_start = [round(x, 2) for x in os.getloadavg()]
        run = time_each(fn, [r["text"] for r in picked], expected=expected, say=say, every=a.every, warmup=a.warmup)
        load_end = [round(x, 2) for x in os.getloadavg()]
        rec = build_record(run["ms"], model=a.model, tag=a.tag, machine=machine, threads=threads, dtype=info["dtype"],
                           wrong=run["wrong"], load={"start": load_start, "end": load_end},
                           versions=info["versions"], data_sha=data_sha, warmup=a.warmup,
                           date=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))
        rec["source"] = _rel(out)
        _write_json(out, rec)
    except (ValueError, RuntimeError, FileNotFoundError, json.JSONDecodeError) as e:
        return _fail(str(e))
    say(f"latency: median {rec['median']:.1f} ms, p95 {rec['p95']:.1f} ms over {rec['messages']} messages "
        f"({a.model}, {a.tag}, {threads} threads, {info['dtype']}); load average {load_start[0]} to {load_end[0]}; "
        f"wrote {out.name}")
    return 0


def merge(a) -> int:
    try:
        records = []
        for path in a.record:
            try:
                records.append(json.loads(Path(path).read_text()))
            except FileNotFoundError:
                raise FileNotFoundError(f"record not found: {path}") from None
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}: not valid JSON ({e})") from None
        block = merge_records(a.results, records)
    except (ValueError, RuntimeError, FileNotFoundError) as e:
        return _fail(str(e))
    say(f"merged {', '.join(r['tag'] for r in records)} into {Path(a.results).name}; "
        f"latency_ms now has {', '.join(block)}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("measure", help="time the packaged model and write a record")
    s.add_argument("--model", choices=sorted(MODELS), required=True)
    s.add_argument("--tag", required=True, help="the machine, a short lowercase word (mac, hetzner)")
    s.add_argument("--dir", type=Path, default=None, help="the upload folder (default .hf-bundle/model-<model>)")
    s.add_argument("--threads", type=int, default=THREADS)
    s.add_argument("--n", type=int, default=N_MESSAGES)
    s.add_argument("--every", type=int, default=EVERY)
    s.add_argument("--warmup", type=int, default=WARMUP)
    s.add_argument("--rows", type=Path, default=ROWS_PATH)
    s.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    s.add_argument("--predictions", type=Path, default=None)
    s.add_argument("--out", type=Path, default=None, help="the record (default release/hf/<model>/latency_<tag>.json)")
    g = sub.add_parser("merge", help="copy record summaries into the latency_ms block of a results.json")
    g.add_argument("--results", type=Path, required=True)
    g.add_argument("--record", type=Path, nargs="+", required=True)
    a = ap.parse_args(argv)
    return measure(a) if a.command == "measure" else merge(a)


if __name__ == "__main__":
    sys.exit(main())
