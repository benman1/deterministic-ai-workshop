"""Small-decoder comparison rows for the Qwen3.5 head (task 1.10 of docs/hf_release_plan.md).

    .venv/bin/python release/hf/decoder_comparison.py [--models K,K] [--probe] [--rows P] [--manifest P]
        [--results P] [--features-dir D] [--reextract]

Why: the card says where the Qwen3.5-0.8B-Base head ranks (181 of 200). A reader will ask whether another small
decoder does better under the same recipe, so this measures four on the same 1,200 messages, the same splits and
the same head as task 1.7. They are comparison rows only. Whether to publish them was decided before the run
(release/hf/qwen/PROTOCOL.md, "task 1.10 pre-registration"), so no result can select the release.

Per model, in order (each stop exits 1 with a message; a row is written only when its model finished):
  1. Check the data against MANIFEST.md and against the data hash in results.json, and check that the kernel's
     free-memory percentage is at least 25. All of this happens before any model loads.
  2. Download the model at its pinned revision, then load the tokenizer and the backbone (AutoModel, float32, CPU).
     A model that does not load in this environment gets a skipped row with the exact error. No workaround is tried.
  3. Check the tokenisation of all 1,200 messages (no message over 256 tokens, no special token last), time 10
     messages and write the estimate for 1,200, then extract the final-norm hidden state at the last token, one
     message per forward pass, one flushed line per 100. Saved to --features-dir as decoder_features_<key>.npz.
  4. Time one message per call over the first 100 test messages for this model and for bge-small in the same
     process, so the latency figures share one machine, one thread count and one method.
  5. Fit the head with fit_head.run_split (task 1.7's procedure: scale only, no intercept, C on calibration,
     temperature on calibration, test scored once) and fit_head.cross_validate (the folds of task 1.3), and set
     `comparison_rows[<key>]` of results.json. A rerun replaces only the keys it runs.

Order: fit_head.py rewrites results.json from nothing, so run this after it, then baselines.py and
score_quantized.py if they have not run.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "qwen"))

import cv_router  # noqa: E402  (read_results)
import embedding_comparison as ec  # noqa: E402  (measure_latency, add_comparison_row, BgeEncoder)
import extract_features as ef  # noqa: E402  (estimate_seconds)
import fit_head as fh  # noqa: E402  (run_split, cross_validate)
import meridian as m  # noqa: E402  (hardware)
import train_router as tr  # noqa: E402  (load_rows, check_rows, _versions)

MAX_LENGTH = 256
MEMORY_FLOOR_PERCENT = 25          # PROTOCOL.md, task 1.10: the rules that replaced the swap-share rule, in two steps
THROUGHPUT_FACTOR = 3.0            # stop if 100 messages average more than this times the timed estimate per message
FIRST_N = 50
SLOW_FACTOR = 2.0                  # stop if the first 50 messages take more than this times the timed estimate
PROBE_N = 10
SOURCE_SCRIPT = "release/hf/decoder_comparison.py"
PROTOCOL = "release/hf/qwen/PROTOCOL.md (task 1.10 pre-registration)"
DATA_FILE = "release/hf/sources/meridian_triage.jsonl"
SOURCES = HERE / "sources"
RESULTS_PATH = HERE / "qwen" / "results.json"
DECISION = ("Comparison row only. Decided before the run (plan task 1.10 and its pre-registration in PROTOCOL.md) "
            "that it is not published and cannot change the card headline, so the result cannot select the release.")
CV_NOTE = ("This cross-validation is pre-registered with the row (PROTOCOL.md, task 1.10, method item 5), so it is not a post hoc addendum. "
           "Same folds as task 1.3; the scale, C and head are fitted inside each fold on its training part.")
ALLOW = ["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "LICENSE*"]

MODELS = {
    "qwen3_0.6b_base": {
        "repo": "Qwen/Qwen3-0.6B-Base", "revision": "da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
        "hub_parameters": 596049920, "architecture": "Qwen3ForCausalLM", "stage": "base",
        "licence": "Apache-2.0 (`license: apache-2.0` in the model's README frontmatter and the `license:apache-2.0` "
                   "Hub tag, read 2026-12-10)"},
    "smollm2_360m": {
        "repo": "HuggingFaceTB/SmolLM2-360M", "revision": "f8027fd0eaeea54caa13c31d31b9fdc459c38b49",
        "hub_parameters": 361821120, "architecture": "LlamaForCausalLM", "stage": "base",
        "licence": "Apache-2.0 (`license: apache-2.0` in the model's README frontmatter and the `license:apache-2.0` "
                   "Hub tag, read 2026-12-10)"},
    "granite_4.0_350m": {
        "repo": "ibm-granite/granite-4.0-350m", "revision": "bd8a1497065c0d6ba1ef19af6b0d2b14bacf71c2",
        "hub_parameters": 352379904, "architecture": "GraniteMoeHybridForCausalLM", "stage": "instruct",
        "stage_note": "The repository is the instruction-tuned release (its README: \"a lightweight instruct model "
                      "finetuned from Granite-4.0-350M-Base\"). The plan names this id; the base sibling "
                      "ibm-granite/granite-4.0-350m-base exists and was not run.",
        "licence": "Apache-2.0 (`license: apache-2.0` in the model's README frontmatter and the `license:apache-2.0` "
                   "Hub tag, read 2026-12-10)"},
    "lfm2.5_350m_base": {
        "repo": "LiquidAI/LFM2.5-350M-Base", "revision": "9960764e30892e01f29a6dc23df2533fcd8bd5ae",
        "hub_parameters": 354483968, "architecture": "Lfm2ForCausalLM", "stage": "base",
        "licence": "Other: LFM Open License v1.0 (`license: other`, `license_name: lfm1.0`, `license_link: LICENSE` in "
                   "the README frontmatter; the LICENSE file begins \"LFM Open License v1.0\" and its section 5 conditions "
                   "Commercial Use on the user not exceeding the Threshold of annual revenue of US$10,000,000; read "
                   "2026-12-10). Comparison row only; the licence text travels with any redistribution.",
        "licence_file": "release/hf/sources/lfm2.5-350m-base_LICENSE.txt"},
}


class ModelLoadError(RuntimeError):
    """The model or its tokenizer does not load in this environment. The model is skipped and the reason recorded."""


# ---- memory and the stop rules ---------------------------------------------------------------

_SWAP = re.compile(r"total\s*=\s*([0-9.]+)M\s+used\s*=\s*([0-9.]+)M")


def parse_swap(text: str):
    """(total_mb, used_mb) from `sysctl vm.swapusage` text, or None if the text cannot be read."""
    found = _SWAP.search(text or "")
    return None if not found else (float(found.group(1)), float(found.group(2)))


def parse_level(text: str):
    """The integer percentage in `sysctl -n kern.memorystatus_level` output, or None."""
    text = (text or "").strip()
    return int(text) if re.fullmatch(r"\d{1,3}", text) else None


def _sysctl(*names):
    try:
        return subprocess.check_output(["sysctl", "-n", *names], text=True, stderr=subprocess.DEVNULL, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return ""


def read_memory() -> dict:
    """Free-memory percentage (the kernel's figure) and swap in use now. A value is None where it cannot be read."""
    swap = parse_swap(_sysctl("vm.swapusage"))
    return {"free_percent": parse_level(_sysctl("kern.memorystatus_level")),
            "swap_used_mb": None if swap is None else swap[1], "swap_total_mb": None if swap is None else swap[0]}


def describe_memory(mem: dict) -> str:
    free = "unknown" if mem.get("free_percent") is None else f"{mem['free_percent']}%"
    swap = "unknown" if mem.get("swap_used_mb") is None else f"{mem['swap_used_mb']:.0f} MB"
    return f"memory free {free}, swap in use {swap}"


def launch_problem(mem: dict):
    """A sentence if memory is too short to start, else None."""
    free = mem.get("free_percent")
    if free is not None and free < MEMORY_FLOOR_PERCENT:
        return f"free memory is {free}% at launch, under the floor of {MEMORY_FLOOR_PERCENT}%; free memory first"
    return None


def stop_reason(*, n_tokens, last, last_token_id, special_ids, memory=None, elapsed_first50=None,
                estimate_first50=None, slow_factor=SLOW_FACTOR, chunk_seconds_per_message=None,
                estimate_per_message=None, throughput_factor=THROUGHPUT_FACTOR):
    """The first stop rule that applies to this message, as a sentence, or None. See PROTOCOL.md, task 1.10.

    Swap in use is recorded in the log and the row and is not a stop rule: it counts pages that other processes
    pushed out and it grows with their paging (PROTOCOL.md, the two amendments of 10 December 2026)."""
    last = np.asarray(last)
    if np.isnan(last).any():
        return "a feature is NaN"
    if np.isinf(last).any():
        return "a feature is infinite"
    if n_tokens > MAX_LENGTH:
        return f"the message needs {n_tokens} tokens, over the limit of {MAX_LENGTH}"
    if last_token_id in special_ids:
        return f"the last token (id {last_token_id}) is a special token, so it is not the last token of the text"
    free = (memory or {}).get("free_percent")
    if free is not None and free < MEMORY_FLOOR_PERCENT:
        return f"free memory is {free}%, under the floor of {MEMORY_FLOOR_PERCENT}%"
    if elapsed_first50 is not None and estimate_first50 is not None and elapsed_first50 > slow_factor * estimate_first50:
        return (f"the first {FIRST_N} messages took {elapsed_first50:.1f} s, more than {slow_factor:g} times the "
                f"estimate of {estimate_first50:.1f} s")
    if (chunk_seconds_per_message is not None and estimate_per_message is not None
            and chunk_seconds_per_message > throughput_factor * estimate_per_message):
        return (f"the last messages averaged {chunk_seconds_per_message:.3f} s each, more than {throughput_factor:g} "
                f"times the estimate of {estimate_per_message:.3f} s")
    return None


# ---- the only code that loads a model --------------------------------------------------------

class Backbone:
    """A frozen decoder: AutoModel in float32 on the CPU, reading the final-norm hidden state at the last token."""

    def __init__(self, key: str, spec: dict):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModel, AutoTokenizer

        t0 = time.perf_counter()
        try:
            path = snapshot_download(spec["repo"], revision=spec["revision"], allow_patterns=ALLOW)
        except Exception as e:  # network, access or a missing revision: this run failed, the model did not
            raise RuntimeError(f"could not download {spec['repo']} at {spec['revision'][:8]}: {type(e).__name__}: {e}") from e
        try:
            self.tok = AutoTokenizer.from_pretrained(path)
            self.model = AutoModel.from_pretrained(path, dtype=torch.float32).eval()
        except MemoryError as e:
            raise RuntimeError(f"out of memory loading {spec['repo']}") from e
        except Exception as e:  # any other failure is the model not loading here: skip it and say why
            raise ModelLoadError(f"{type(e).__name__}: {e}") from e
        self.torch = torch
        self.n_parameters = int(sum(p.numel() for p in self.model.parameters()))
        self.special_token_ids = set(self.tok.all_special_ids)
        self.load_seconds = time.perf_counter() - t0

    def token_ids(self, text: str) -> list[int]:
        return list(self.tok(text, add_special_tokens=True)["input_ids"])

    def embed_one(self, text: str):
        """(last, n_tokens, last_token_id): one forward pass, batch of 1, no padding, no truncation."""
        ids = self.tok(text, return_tensors="pt", add_special_tokens=True)["input_ids"]
        n = int(ids.shape[1])
        if n == 0:
            raise ValueError("message has no tokens")
        with self.torch.inference_mode():
            hidden = self.model(input_ids=ids, use_cache=False).last_hidden_state
        return hidden[0, -1].float().cpu().numpy().astype(np.float32), n, int(ids[0, -1])


def load_backbone(key: str, spec: dict):
    return Backbone(key, spec)


def make_reference():
    return ec.BgeEncoder()


# ---- tokenisation, timing and extraction -----------------------------------------------------

def check_tokens(backbone, rows: list[dict]) -> dict:
    """Tokenise every message. Stops on a message over the limit or ending in a special token."""
    longest, total = 0, 0
    for r in rows:
        ids = backbone.token_ids(r["text"])
        n = len(ids)
        if n == 0:
            raise RuntimeError(f"stop at {r['id']}: the message has no tokens")
        if n > MAX_LENGTH:
            raise RuntimeError(f"stop at {r['id']}: the message needs {n} tokens, over the limit of {MAX_LENGTH}")
        if ids[-1] in backbone.special_token_ids:
            raise RuntimeError(f"stop at {r['id']}: the last token (id {ids[-1]}) is a special token, so it is not "
                               "the last token of the text")
        longest, total = max(longest, n), total + n
    return {"longest_message_tokens": longest, "total_tokens": total, "messages": len(rows)}


def time_probe(backbone, texts: list[str], warmup: int = 1) -> float:
    """Mean seconds per message over `texts` after `warmup` passes, one message per call."""
    if len(texts) <= warmup:
        raise ValueError(f"the probe needs more than {warmup} messages, got {len(texts)}")
    for t in texts[:warmup]:
        backbone.embed_one(t)
    t0 = time.perf_counter()
    for t in texts[warmup:]:
        backbone.embed_one(t)
    return (time.perf_counter() - t0) / (len(texts) - warmup)


def extract_all(backbone, rows: list[dict], *, estimate_per_message: float, every: int = 100, log=None,
                read_memory=read_memory, check_every: int = 10, slow_factor: float = SLOW_FACTOR,
                throughput_factor: float = THROUGHPUT_FACTOR, clock=time.perf_counter):
    """All rows in order. One flushed line per `every` messages. Returns (ids, last, info).

    Raises RuntimeError at the first message that trips a stop rule, naming its id."""
    if not rows:
        raise ValueError("no messages to extract")
    estimate_first = ef.estimate_seconds(estimate_per_message, FIRST_N)
    log = log or (lambda s: print(s, flush=True))
    ids, lasts, longest, mem = [], [], 0, {}
    t0 = chunk_t0 = clock()
    for i, row in enumerate(rows, 1):
        last, n, last_id = backbone.embed_one(row["text"])
        now = clock()
        elapsed = now - t0
        if i == 1 or i % check_every == 0:
            mem = read_memory()
        boundary = i % every == 0
        why = stop_reason(n_tokens=n, last=last, last_token_id=last_id, special_ids=backbone.special_token_ids,
                          memory=mem, elapsed_first50=elapsed if i == FIRST_N else None,
                          estimate_first50=estimate_first if i == FIRST_N else None, slow_factor=slow_factor,
                          chunk_seconds_per_message=(now - chunk_t0) / every if boundary else None,
                          estimate_per_message=estimate_per_message, throughput_factor=throughput_factor)
        if why is not None:
            raise RuntimeError(f"stop at {row['id']} (message {i}): {why}")
        if boundary:
            chunk_t0 = now
        ids.append(row["id"])
        lasts.append(last)
        longest = max(longest, n)
        if boundary or i == len(rows):
            log(f"extracted {i:5d}/{len(rows)}  {elapsed:7.1f} s  {elapsed / i:.3f} s per message  "
                f"mean norm {float(np.linalg.norm(np.stack(lasts), axis=1).mean()):8.2f}  {describe_memory(mem)}")
    return ids, np.stack(lasts).astype(np.float32), {"longest_message_tokens": longest}


# ---- features file ---------------------------------------------------------------------------

def save_features(path: Path, rows: list[dict], X: np.ndarray, revision: str, data_sha256: str) -> None:
    """ids, last, the model revision and the data hash, in one npz (no pickle). Atomic."""
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2 or X.shape[0] != len(rows):
        raise ValueError(f"{len(rows)} messages but {X.shape[0]} vector(s)")
    if not np.isfinite(X).all():
        raise ValueError("features contain NaN or infinite values")
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as fh_:
            np.savez(fh_, ids=np.array([r["id"] for r in rows]), last=X, revision=np.array(revision),
                     data_sha256=np.array(data_sha256))
        os.replace(tmp, path)
        path.chmod(0o644)
    finally:
        tmp.unlink(missing_ok=True)


def load_features(path: Path, rows: list[dict], revision: str, data_sha256: str) -> np.ndarray:
    """The saved `last` vectors, checked row by row and against the model revision and the data hash."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"features file not found: {path}")
    z = np.load(path, allow_pickle=False)
    for key in ("ids", "last", "revision", "data_sha256"):
        if key not in z.files:
            raise ValueError(f"{path} has no array {key}; rerun with --reextract")
    ids, X = z["ids"], z["last"]
    if len(ids) != len(rows) or X.shape[0] != len(rows):
        raise ValueError(f"features file has {len(ids)} ids and {X.shape[0]} vectors but there are {len(rows)} messages")
    for i, (got, r) in enumerate(zip(ids, rows)):
        if str(got) != r["id"]:
            raise ValueError(f"features row {i} is for {str(got)!r} but the messages file has {r['id']!r}")
    if str(z["revision"]) != revision:
        raise ValueError(f"features were made with revision {str(z['revision'])!r}, this run pins {revision!r}; "
                         "rerun with --reextract")
    if str(z["data_sha256"]) != data_sha256:
        raise ValueError("features were made for different data (the hash differs); rerun with --reextract")
    return X.astype(np.float32)


# ---- the rows --------------------------------------------------------------------------------

def _model_block(spec: dict) -> dict:
    block = {"repo": spec["repo"], "revision": spec["revision"], "licence": spec["licence"],
             "architecture": spec["architecture"], "stage": spec["stage"], "parameters_hub": spec["hub_parameters"]}
    for extra in ("stage_note", "licence_file"):
        if extra in spec:
            block[extra] = spec[extra]
    return block


def build_row(key: str, spec: dict, rows: list[dict], X: np.ndarray, latency: dict, reference_latency: dict,
              meta: dict, n_parameters: int, expected: dict | None = None) -> dict:
    """Fit the head on `X` with the procedure of task 1.7 and return the comparison row."""
    res, _, _ = fh.run_split(rows, X, expected=expected)
    cv = fh.cross_validate(rows, X)
    cv_block = {**fh._cv_summary(cv), "post_hoc": False, "note": CV_NOTE}
    return {
        "id": f"{key}_head",
        "task": "1.10 of docs/hf_release_plan.md",
        "description": f"{spec['repo']}, frozen, float32: the final-norm hidden state at the last token with the primary "
                       "head of task 1.7 (scale only, no intercept, C on calibration, the same grid), on the same splits",
        "features": "last",
        "fit_intercept": False,
        "centred": False,
        "packaged": False,
        "can_change_headline": False,
        "published": False,
        "decision": DECISION,
        "source_script": SOURCE_SCRIPT,
        "protocol": PROTOCOL,
        "model": {**_model_block(spec), "parameters_loaded": int(n_parameters),
                  "parameters_note": "parameters_loaded counts the backbone only (AutoModel: no language-model head); "
                                     "parameters_hub is the Hub's safetensors.total for the repository",
                  "dtype": "float32", "dtype_note": "any bf16 checkpoint is upcast on load",
                  "pooling": "last token: the final-norm hidden state at the last position of the encoding",
                  "input": "The message text as it is, with the tokenizer's default special tokens and no "
                           "instruction, template or added token. Batch of 1, no padding, no truncation.",
                  "max_length": MAX_LENGTH, "dimensions": int(np.asarray(X).shape[1]),
                  "longest_message_tokens": meta.get("longest_message_tokens")},
        "data": {**meta["data"], "split_sizes": {"train": res["head"]["train"]["n"],
                                                 "calibration": res["head"]["calibration"]["n"],
                                                 "test": res["test"]["n"]}},
        "head": res["head"],
        "test": res["test"],
        "calibration_quality": res["calibration_quality"],
        "bootstrap": res["bootstrap"],
        "cv": cv_block,
        "latency": latency,
        "reference_model": f"{tr.REPO} at {tr.REVISION}, timed in the same process by the same method",
        "reference_latency": reference_latency,
        "features_file": meta["features_file"],
        "machine": meta["machine"],
        "threads": meta["threads"],
        "load": meta["load"],
        "versions": meta["versions"],
        "date": meta["date"],
    }


def skipped_row(key: str, spec: dict, reason: str, meta: dict) -> dict:
    """The row of a model that did not load: the reason, the source and the labels, and no numbers."""
    return {
        "id": f"{key}_head",
        "task": "1.10 of docs/hf_release_plan.md",
        "skipped": True,
        "reason": reason,
        "reason_rule": "PROTOCOL.md, task 1.10: a model that does not load in transformers 4.57.6 on this Mac is "
                       "skipped and its row records the exact error; no workaround is tried",
        "packaged": False,
        "can_change_headline": False,
        "published": False,
        "decision": DECISION,
        "source_script": SOURCE_SCRIPT,
        "protocol": PROTOCOL,
        "model": _model_block(spec),
        "machine": meta["machine"],
        "versions": meta["versions"],
        "date": meta["date"],
    }


def _meta(sha: str, features_path: Path | None) -> dict:
    import torch

    load = os.getloadavg()[0] if hasattr(os, "getloadavg") else None
    meta = {"data": {"file": DATA_FILE, "sha256": sha}, "machine": m.hardware(),
            "threads": int(torch.get_num_threads()), "versions": tr._versions(),
            "load": {"load_average_1m": load, **read_memory()},
            "date": datetime.now(timezone.utc).replace(microsecond=0).isoformat()}
    if features_path is not None and Path(features_path).is_file():
        meta["features_file"] = {"file": _relative(features_path),
                                 "sha256": hashlib.sha256(Path(features_path).read_bytes()).hexdigest()}
    return meta


def _relative(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return Path(path).name


# ---- main ------------------------------------------------------------------------------------

def _fail(message: str) -> int:
    print(f"decoder_comparison: {message}", file=sys.stderr)
    return 1


def main(argv=None, load_backbone=load_backbone, make_reference=make_reference, read_memory=read_memory,
         slow_factor: float = SLOW_FACTOR, throughput_factor: float = THROUGHPUT_FACTOR) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", default=",".join(MODELS), help="comma-separated row keys (default: all four)")
    ap.add_argument("--probe", action="store_true", help="load, check tokens and time 10 messages; write nothing")
    ap.add_argument("--rows", type=Path, default=tr.ROWS_PATH)
    ap.add_argument("--manifest", type=Path, default=tr.MANIFEST_PATH)
    ap.add_argument("--results", type=Path, default=RESULTS_PATH)
    ap.add_argument("--features-dir", type=Path, default=SOURCES)
    ap.add_argument("--reextract", action="store_true", help="extract again even if saved features exist")
    a = ap.parse_args(argv)
    say = lambda s: print(s, flush=True)  # noqa: E731

    keys = [k.strip() for k in a.models.split(",") if k.strip()]
    unknown = [k for k in keys if k not in MODELS]
    if unknown or not keys:
        return _fail(f"unknown model key(s) {unknown or a.models!r}; valid keys: {', '.join(MODELS)}")
    try:
        try:
            results = cv_router.read_results(a.results)
        except FileNotFoundError as e:
            raise FileNotFoundError(f"{e}; run release/hf/qwen/fit_head.py first") from e
        rows = tr.load_rows(a.rows, a.manifest)
        tr.check_rows(rows)
        sha = hashlib.sha256(Path(a.rows).read_bytes()).hexdigest()
        if results.get("data", {}).get("sha256") != sha:
            raise ValueError(f"{a.results} was written for different data (its sha256 differs from {a.rows})")
        launch_mem = read_memory()
        problem = launch_problem(launch_mem)
        if problem:
            raise RuntimeError(problem)
    except (RuntimeError, ValueError, OSError) as e:
        return _fail(str(e))

    texts = [r["text"] for r in rows]
    test_texts = [r["text"] for r in rows if r["split"] == "test"]
    say(f"data ok: {len(rows)} rows; {describe_memory(launch_mem)}; load average {os.getloadavg()[0]:.2f}; "
        f"models {', '.join(keys)}")
    saved = {}
    if not a.reextract and not a.probe:
        for key in keys:                         # a stale or damaged features file stops the run before any model loads
            feats = Path(a.features_dir) / f"decoder_features_{key}.npz"
            if feats.is_file():
                try:
                    saved[key] = load_features(feats, rows, MODELS[key]["revision"], sha)
                except (ValueError, OSError) as e:
                    return _fail(f"{key}: {e}")
    reference = None
    for key in keys:
        spec = MODELS[key]
        feats = Path(a.features_dir) / f"decoder_features_{key}.npz"
        t_model = time.perf_counter()
        try:
            try:
                backbone = load_backbone(key, spec)
            except ModelLoadError as e:
                if a.probe:
                    say(f"would skip {key}: {e}")
                    continue
                meta = _meta(sha, None)
                ec.add_comparison_row(a.results, key, skipped_row(key, spec, str(e), meta))
                say(f"skipped {key}: {e}")
                continue
            say(f"{key}: loaded {spec['repo']} at {spec['revision'][:8]}, {backbone.n_parameters:,} parameters "
                f"(Hub {spec['hub_parameters']:,}), float32")
            stats = check_tokens(backbone, rows)
            say(f"{key}: tokens ok, longest message {stats['longest_message_tokens']}, none ends in a special token")
            X = saved.get(key)
            if X is not None:
                say(f"{key}: reusing {len(X)} saved features from {feats} (revision {spec['revision'][:8]})")
            else:
                per_message = time_probe(backbone, texts[:PROBE_N + 1])
                say(f"{key}: probe {per_message:.3f} s per message; estimate for {len(rows)} messages "
                    f"{ef.estimate_seconds(per_message, len(rows)):.0f} s")
                if a.probe:
                    backbone = None
                    gc.collect()
                    continue
                _, X, info = extract_all(backbone, rows, estimate_per_message=per_message, log=say, read_memory=read_memory,
                                      slow_factor=slow_factor, throughput_factor=throughput_factor)
                save_features(feats, rows, X, spec["revision"], sha)
                say(f"{key}: saved features to {feats}")
            if reference is None:
                reference = make_reference()
            latency = ec.measure_latency(lambda t: backbone.embed_one(t), test_texts, log=say, label=key)
            ref_latency = ec.measure_latency(lambda t: reference.encode([t], batch_size=1), test_texts, log=say,
                                             label="bge-small")
            meta = _meta(sha, feats)
            meta["longest_message_tokens"] = stats["longest_message_tokens"]
            row = build_row(key, spec, rows, X, latency, ref_latency, meta, backbone.n_parameters)
            ec.add_comparison_row(a.results, key, row)
        except (RuntimeError, ValueError, OSError) as e:
            return _fail(f"{key}: {e}")
        t, head, cv = row["test"], row["head"], row["cv"]
        say(f"{key}: test {t['k']}/{t['n']} = {t['accuracy']:.3f}  Wilson {t['wilson'][0]:.3f} to {t['wilson'][1]:.3f}  "
            f"cluster {t['cluster_ci'][0]:.3f} to {t['cluster_ci'][1]:.3f}  macro-F1 {t['macro_f1']:.3f}  "
            f"C={head['C']}  T={head['temperature']:.3f}  cv pooled {cv['pooled']['k']}/{cv['pooled']['n']}")
        say(f"{key}: latency median {latency['median_ms']:.1f} ms (p95 {latency['p95_ms']:.1f}) against bge-small "
            f"{ref_latency['median_ms']:.1f} ms (p95 {ref_latency['p95_ms']:.1f}), batch of 1, {meta['threads']} threads; "
            f"model done in {time.perf_counter() - t_model:.0f} s")
        del backbone
        gc.collect()
    return 0


if __name__ == "__main__":
    sys.exit(main())
