"""Extract frozen Qwen3.5-0.8B-Base features for the Meridian messages (task 1.6 of docs/hf_release_plan.md).

    python extract_features.py --mode probe --dtype float32            # time 10 messages, write nothing
    python extract_features.py --mode probe --dtype bfloat16
    python extract_features.py --mode full --estimate-per-message S    # all 1,200 messages

The procedure is release/hf/qwen/PROTOCOL.md, design item 3 and the stop rules. One message per forward
pass, batch of 1, no padding, no truncation (a message over 256 tokens stops the run). Two vectors per
message from the same pass, both float32 with 1,024 values:
    last  the final-norm hidden state at the last token, which is the input that `score` receives
    mean  the mean of the final-norm hidden state over all positions (a labelled comparison only)
Only the Python standard library, numpy, torch and transformers are needed, so the script runs on the
Hetzner box with /root/p38-scratch/.venv. Run it with `-I` there. Every line is flushed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import verify_sources  # noqa: E402  (parse_manifest, sha256_of)

REPO = "Qwen/Qwen3.5-0.8B-Base"
REVISION = "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"  # reported by the Hub on 2026-12-09
NUM_LABELS = 8
MAX_LENGTH = 256
HIDDEN = 1024
SCORE_TOL = 1e-5
LM_PREFIX = "model.language_model."
CHECKPOINT_FILE = "model.safetensors-00001-of-00001.safetensors"
WEIGHT_ROWS = 256
WEIGHT_TOL = 1e-6
FIRST_N = 50
RSS_LIMIT_MB = 5200.0          # PROTOCOL.md: stop if resident memory passes 5.2 GB. Applied to anonymous memory
#                                (VmRSS also counts the memory-mapped checkpoint, 1.7 GB the kernel can drop; see Outcome)
AVAIL_FLOOR_MB = 400.0         # added here: the kernel's out-of-memory killer picks other people's processes
FP32_MIN_AVAILABLE_MB = 5000.0  # PROTOCOL.md: bf16 only if available memory is under 5 GB at launch
SOURCES = HERE.parent / "sources"
ROWS_PATH = SOURCES / "meridian_triage.jsonl"
MANIFEST_PATH = SOURCES / "MANIFEST.md"
OUT_PATH = SOURCES / "qwen_features.npz"


# ---- numbers and rules -----------------------------------------------------------------------

def estimate_seconds(per_message_s: float, n: int) -> float:
    """Seconds for n messages at a timed per-message cost."""
    if not isinstance(per_message_s, (int, float)) or not math.isfinite(per_message_s) or per_message_s <= 0:
        raise ValueError(f"per-message time must be a positive finite number, got {per_message_s!r}")
    return float(per_message_s) * n


def pick_dtype(available_mb: float) -> str:
    """float32 unless under 5 GB is available at launch (PROTOCOL.md, design item 2)."""
    return "float32" if available_mb >= FP32_MIN_AVAILABLE_MB else "bfloat16"


def stop_reason(*, n_tokens, last, mean, anon_mb, swap_used_mb, avail_mb,
                elapsed_first50=None, estimate_first50=None):
    """The first stop rule that applies to this message, as a sentence, or None. See PROTOCOL.md, stop rules."""
    if np.isnan(last).any() or np.isnan(mean).any():
        return "a feature is NaN"
    if np.isinf(last).any() or np.isinf(mean).any():
        return "a feature is infinite"
    if n_tokens > MAX_LENGTH:
        return f"the message needs {n_tokens} tokens, over the limit of {MAX_LENGTH}"
    if anon_mb > RSS_LIMIT_MB:
        return f"anonymous resident memory {anon_mb:.0f} MB passes the limit of {RSS_LIMIT_MB:.0f} MB"
    if swap_used_mb > 0:
        return f"swap is in use ({swap_used_mb:.0f} MB)"
    if avail_mb < AVAIL_FLOOR_MB:
        return f"available memory {avail_mb:.0f} MB is under the floor of {AVAIL_FLOOR_MB:.0f} MB"
    if elapsed_first50 is not None and estimate_first50 is not None and elapsed_first50 > 2 * estimate_first50:
        return (f"the first {FIRST_N} messages took {elapsed_first50:.1f} s, more than twice "
                f"the estimate of {estimate_first50:.1f} s")
    return None


def log_line(count: int, elapsed: float, norm: float, anon_mb: float, rss_mb: float) -> str:
    return (f"extracted {count:5d}  {elapsed:7.1f} s  last-norm {norm:7.2f}  "
            f"anon {anon_mb:6.0f} MB  rss {rss_mb:6.0f} MB")


def read_resources() -> dict:
    """Resident memory of this process, swap in use and available memory, in MB, from /proc (Linux)."""
    status, meminfo = Path("/proc/self/status"), Path("/proc/meminfo")
    if not (status.exists() and meminfo.exists()):
        return dict(rss_mb=0.0, peak_mb=0.0, anon_mb=0.0, file_mb=0.0, swap_used_mb=0.0, avail_mb=float("inf"), measured=False)

    def kb(text: str, key: str) -> float:
        for line in text.splitlines():
            if line.startswith(key + ":"):
                return float(line.split()[1])
        raise RuntimeError(f"{key} not found in /proc")

    s, mi = status.read_text(), meminfo.read_text()
    return dict(rss_mb=kb(s, "VmRSS") / 1024, peak_mb=kb(s, "VmHWM") / 1024,
                anon_mb=kb(s, "RssAnon") / 1024, file_mb=kb(s, "RssFile") / 1024,
                swap_used_mb=(kb(mi, "SwapTotal") - kb(mi, "SwapFree")) / 1024,
                avail_mb=kb(mi, "MemAvailable") / 1024, measured=True)


# ---- data ------------------------------------------------------------------------------------

def check_data(rows_path: Path, manifest_path: Path) -> None:
    """Raise unless the data file matches its row in the manifest (size and SHA-256)."""
    rows_path, manifest_path = Path(rows_path), Path(manifest_path)
    if not rows_path.is_file():
        raise FileNotFoundError(f"data file not found: {rows_path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest not found: {manifest_path}")
    entries = {r["file"]: r for r in verify_sources.parse_manifest(manifest_path.read_text())}
    entry = entries.get(rows_path.name)
    if entry is None:
        raise RuntimeError(f"{rows_path.name} is not listed in {manifest_path.name}")
    size, digest = rows_path.stat().st_size, verify_sources.sha256_of(rows_path)
    if size != entry["size"] or digest != entry["sha256"]:
        raise RuntimeError(f"{rows_path.name} does not match the manifest: size {size} against {entry['size']}, "
                           f"hash {digest[:12]} against {entry['sha256'][:12]}")


def load_rows(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"no rows in {path}")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("row ids are not unique")
    return rows


# ---- extraction ------------------------------------------------------------------------------

def pool_hidden(hidden):
    """hidden is (1, T, D). Return (last, mean) as float32 numpy vectors of length D."""
    h = hidden[0].float()
    return h[-1].detach().cpu().numpy().astype(np.float32), h.mean(0).detach().cpu().numpy().astype(np.float32)


def extract_one(model, tok, text: str, max_length: int = MAX_LENGTH):
    """One forward pass of the backbone. Returns (last, mean, n_tokens). No padding, no truncation."""
    import torch

    ids = tok(text, return_tensors="pt", add_special_tokens=True)["input_ids"]
    n = int(ids.shape[1])
    if n == 0:
        raise ValueError("message has no tokens")
    if n > max_length:
        raise ValueError(f"message has {n} tokens, more than the limit of {max_length}")
    with torch.inference_mode():
        hidden = model.model(input_ids=ids).last_hidden_state
    last, mean = pool_hidden(hidden)
    return last, mean, n


def check_weights(model, checkpoint_path, rows: int = WEIGHT_ROWS, tol: float = WEIGHT_TOL):
    """Every `model.language_model.*` tensor of the loaded model equals the one in the checkpoint file.

    A name mismatch on loading leaves a backbone at its random start, and every shape check still passes,
    so this compares values: the whole tensor for vectors, the first `rows` rows for matrices. The vision
    tower and the `mtp.*` head are left out because the features never touch them.
    Returns (tensors compared, largest absolute difference). Raises RuntimeError on any difference or any
    tensor that only one side has."""
    from safetensors import safe_open

    state = {k: v for k, v in model.state_dict().items() if k.startswith(LM_PREFIX)}
    with safe_open(str(checkpoint_path), framework="pt") as f:
        ckpt = {k for k in f.keys() if k.startswith(LM_PREFIX)}
        if not ckpt:
            raise RuntimeError(f"no {LM_PREFIX}* tensors in {checkpoint_path}")
        only_model = sorted(set(state) - ckpt)
        if only_model:
            raise RuntimeError(f"model tensors not in the checkpoint: {', '.join(only_model[:5])}")
        only_file = sorted(ckpt - set(state))
        if only_file:
            raise RuntimeError(f"checkpoint tensors not in the model: {', '.join(only_file[:5])}")
        worst = 0.0
        for name in sorted(state):
            piece = f.get_slice(name)
            n = piece.get_shape()[0]
            if len(piece.get_shape()) >= 2:
                n = min(n, rows)
            have = state[name][:n].detach().cpu()
            want = piece[0:n].to(have.dtype).float()  # a float32 tensor in the file is rounded when loaded as bfloat16
            have = have.float()
            if have.shape != want.shape:
                raise RuntimeError(f"{name} has shape {tuple(have.shape)} in the model and {tuple(want.shape)} in the file")
            diff = float((have - want).abs().max()) if want.numel() else 0.0
            if not diff <= tol:
                raise RuntimeError(f"{name} differs from the checkpoint by {diff:.3g}")
            worst = max(worst, diff)
    return len(state), worst


def score_check(model, tok, texts: list[str], tol: float = SCORE_TOL) -> float:
    """The class's own logits against `score` applied to the saved `last` vector, with a seeded random score.

    Returns the largest absolute difference and raises RuntimeError when it is not under tol."""
    import torch

    torch.manual_seed(0)
    with torch.no_grad():
        model.score.weight.copy_(torch.randn_like(model.score.weight) * 0.02)
    w = model.score.weight.detach().float().cpu().numpy()
    worst = 0.0
    for text in texts:
        last, _, _ = extract_one(model, tok, text)
        ids = tok(text, return_tensors="pt")["input_ids"]
        with torch.inference_mode():
            own = model(input_ids=ids).logits[0].float().cpu().numpy()
        worst = max(worst, float(np.abs(own - last @ w.T).max()))
    if not worst < tol:
        raise RuntimeError(f"score check failed: max abs difference {worst:.2e} is not under {tol:.0e}")
    return worst


def extract_all(model, tok, rows: list[dict], *, estimate_per_message: float, every: int = 50,
                probe_resources=read_resources):
    """All rows in order. One flushed line per `every` messages. Returns (ids, last, mean).

    Raises RuntimeError at the first message that trips a stop rule, naming its id."""
    estimate_first = estimate_seconds(estimate_per_message, FIRST_N)
    ids, lasts, means = [], [], []
    t0 = time.perf_counter()
    for i, row in enumerate(rows, 1):
        try:
            last, mean, n = extract_one(model, tok, row["text"])
        except ValueError as e:
            raise RuntimeError(f"stop at {row['id']}: {e}") from e
        elapsed = time.perf_counter() - t0
        res = probe_resources()
        why = stop_reason(n_tokens=n, last=last, mean=mean, anon_mb=res["anon_mb"], swap_used_mb=res["swap_used_mb"],
                          avail_mb=res["avail_mb"])
        if why is None and i == FIRST_N:
            why = stop_reason(n_tokens=n, last=last, mean=mean, anon_mb=res["anon_mb"], swap_used_mb=res["swap_used_mb"],
                              avail_mb=res["avail_mb"], elapsed_first50=elapsed, estimate_first50=estimate_first)
        if why is not None:
            raise RuntimeError(f"stop at {row['id']} (message {i}): {why}")
        ids.append(row["id"])
        lasts.append(last)
        means.append(mean)
        if i % every == 0 or i == len(rows):
            print(log_line(i, elapsed, float(np.linalg.norm(last)), res["anon_mb"], res["rss_mb"]), flush=True)
    return ids, np.stack(lasts).astype(np.float32), np.stack(means).astype(np.float32)


# ---- the feature file ------------------------------------------------------------------------

def write_features(path: Path, ids: list[str], last: np.ndarray, mean: np.ndarray) -> None:
    """Write ids, last and mean to an .npz (no pickle), through a temporary file and a rename."""
    path = Path(path)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, ids=np.array(ids), last=np.asarray(last, np.float32), mean=np.asarray(mean, np.float32))
    os.replace(tmp, path)


def validate_features(path: Path, rows: list[dict], dim: int = HIDDEN) -> list[str]:
    """One sentence per defect in the feature file. An empty list means it is the acceptance shape."""
    path = Path(path)
    if not path.is_file():
        return [f"{path}: file is missing"]
    problems: list[str] = []
    try:
        z = np.load(path, allow_pickle=False)
    except Exception as e:  # a pickled object array lands here
        return [f"{path}: cannot be read without pickle ({e})"]
    with z:
        for name in ("ids", "last", "mean"):
            if name not in z.files:
                problems.append(f"array {name} is missing")
        if "ids" in z.files and list(map(str, z["ids"])) != [r["id"] for r in rows]:
            problems.append("ids differ from the ids of the rows, in order")
        for name in ("last", "mean"):
            if name not in z.files:
                continue
            a = z[name]
            if a.shape != (len(rows), dim):
                problems.append(f"{name} has shape {a.shape}, expected {(len(rows), dim)}")
            if a.dtype != np.float32:
                problems.append(f"{name} has dtype {a.dtype}, expected float32")
            if np.isnan(a).any():
                problems.append(f"{name} has NaN values")
            if np.isinf(a).any():
                problems.append(f"{name} has infinite values")
    return problems


# ---- model and command line ------------------------------------------------------------------

def load_model(dtype_name: str):
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForSequenceClassification

    tok = AutoTokenizer.from_pretrained(REPO, revision=REVISION)
    model = Qwen3_5ForSequenceClassification.from_pretrained(
        REPO, revision=REVISION, num_labels=NUM_LABELS, dtype=getattr(torch, dtype_name)).eval()
    return tok, model


def _fail(message: str) -> int:
    print(f"ERROR: {message}", file=sys.stderr, flush=True)
    return 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=["probe", "full"], required=True)
    ap.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    ap.add_argument("--rows", type=Path, default=ROWS_PATH)
    ap.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    ap.add_argument("--estimate-per-message", type=float, default=None,
                    help="seconds per message from the probe (full mode)")
    ap.add_argument("--probe-messages", type=int, default=10)
    a = ap.parse_args(argv)

    try:
        check_data(a.rows, a.manifest)
        rows = load_rows(a.rows)
        if a.mode == "full":
            if a.estimate_per_message is None:
                return _fail("full mode needs --estimate-per-message from the probe")
            estimate_seconds(a.estimate_per_message, 1)
            if a.out.exists():
                return _fail(f"{a.out} exists; refusing to overwrite it")
            res = read_resources()
            if res["measured"] and a.dtype != pick_dtype(res["avail_mb"]):
                return _fail(f"{res['avail_mb']:.0f} MB available: the protocol picks {pick_dtype(res['avail_mb'])}, "
                             f"not {a.dtype}; record any deviation in PROTOCOL.md first")
    except (ValueError, RuntimeError, FileNotFoundError) as e:
        return _fail(str(e))

    import torch
    import transformers

    res = read_resources()
    print(f"{a.mode} {a.dtype}: pid {os.getpid()}, torch {torch.__version__}, transformers {transformers.__version__}, "
          f"{torch.get_num_threads()} threads, {platform.machine()}, revision {REVISION[:8]}", flush=True)
    print(f"data ok: {a.rows.name} sha256 {verify_sources.sha256_of(a.rows)[:16]}, {len(rows)} rows; "
          f"rss {res['rss_mb']:.0f} MB, available {res['avail_mb']:.0f} MB, swap used {res['swap_used_mb']:.0f} MB",
          flush=True)

    t0 = time.perf_counter()
    tok, model = load_model(a.dtype)
    res = read_resources()
    print(f"{a.mode} {a.dtype}: loaded in {time.perf_counter() - t0:.1f} s; rss {res['rss_mb']:.0f} MB "
          f"(anonymous {res['anon_mb']:.0f}, file-backed {res['file_mb']:.0f}), peak {res['peak_mb']:.0f} MB, "
          f"available {res['avail_mb']:.0f} MB", flush=True)
    import gc

    gc.collect()
    res = read_resources()
    print(f"{a.mode} {a.dtype}: after gc.collect rss {res['rss_mb']:.0f} MB (anonymous {res['anon_mb']:.0f}, "
          f"file-backed {res['file_mb']:.0f}), available {res['avail_mb']:.0f} MB", flush=True)

    from huggingface_hub import hf_hub_download

    n_tensors, worst_w = check_weights(model, hf_hub_download(REPO, CHECKPOINT_FILE, revision=REVISION))
    print(f"weights check passed: {n_tensors} language_model tensors equal the checkpoint "
          f"(vectors whole, matrices first {WEIGHT_ROWS} rows), max abs difference {worst_w:.2e}", flush=True)

    texts = [r["text"] for r in rows[: a.probe_messages]]
    if a.dtype == "float32":
        diff = score_check(model, tok, texts)
        print(f"score check passed on {len(texts)} messages: max abs difference {diff:.2e} is under 1e-05", flush=True)
    else:
        print("score check skipped: it is defined for float32 only (a bfloat16 score layer rounds its output)", flush=True)

    if a.mode == "probe":
        t = time.perf_counter()
        extract_one(model, tok, texts[0])
        first = time.perf_counter() - t
        t = time.perf_counter()
        extract_one(model, tok, texts[0])
        second = time.perf_counter() - t
        print(f"probe {a.dtype}: first forward pass {first:.3f} s (warm-up), second {second:.3f} s", flush=True)
        t = time.perf_counter()
        pairs = [extract_one(model, tok, x) for x in texts]
        took = time.perf_counter() - t
        per = took / len(texts)
        last, mean = np.stack([p[0] for p in pairs]), np.stack([p[1] for p in pairs])
        res = read_resources()
        print(f"probe {a.dtype}: {len(texts)} messages in {took:.2f} s, {per:.3f} seconds per message; "
              f"shapes last {last.shape} mean {mean.shape}, tokens {min(p[2] for p in pairs)} to {max(p[2] for p in pairs)}, "
              f"finite {bool(np.isfinite(last).all() and np.isfinite(mean).all())}; "
              f"rss {res['rss_mb']:.0f} MB, peak {res['peak_mb']:.0f} MB", flush=True)
        print(f"estimate: {per:.3f} seconds per message, {FIRST_N} messages {per * FIRST_N:.1f} s, "
              f"full run {per * len(rows):.0f} s ({per * len(rows) / 60:.1f} min), {a.dtype}", flush=True)
        return 0

    est = a.estimate_per_message
    print(f"estimate: {est:.3f} seconds per message from the probe, {FIRST_N} messages {est * FIRST_N:.1f} s, "
          f"full run {est * len(rows):.0f} s ({est * len(rows) / 60:.1f} min); stop if the first {FIRST_N} take "
          f"more than {2 * est * FIRST_N:.1f} s", flush=True)
    t0 = time.perf_counter()
    try:
        ids, last, mean = extract_all(model, tok, rows, estimate_per_message=est)
    except RuntimeError as e:
        return _fail(str(e))
    total = time.perf_counter() - t0
    write_features(a.out, ids, last, mean)
    problems = validate_features(a.out, rows)
    if problems:
        return _fail("; ".join(problems))
    res = read_resources()
    digest = hashlib.sha256(a.out.read_bytes()).hexdigest()
    print(f"done: {len(ids)} messages in {total:.1f} s ({total / len(ids):.3f} s per message); peak rss {res['peak_mb']:.0f} MB; "
          f"wrote {a.out} ({a.out.stat().st_size} bytes, sha256 {digest[:16]}); last {last.shape} mean {mean.shape}, no NaN",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
