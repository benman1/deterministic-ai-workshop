"""Baselines table for the Hugging Face release (task 1.4 of docs/hf_release_plan.md).

    .venv/bin/python release/hf/baselines.py [--sources DIR] [--results PATH]

Why: the model cards compare each router with other models and with a floor. Every figure in that
comparison must come from a file in the repo, at a line anyone can open. This script holds the
rows of the plan's workshop inventory, finds each row's source line by searching for a quoted
string (so no line number is typed by hand), checks the row against that line, and writes the
table as the `baselines` key of a model's results.json. Every other key is left alone and a rerun
replaces `baselines`.

A row is one measurement with one source: a count out of n (with the Wilson interval recomputed
here and compared with the interval the source printed), a mean over seeds, or a plain value
(ECE, latency). Sources live in release/hf/sources/ and are listed in its MANIFEST.md with their
hashes. The always-most-common-route row has no source line; it is recomputed from the data.

The 12th row of the plan's inventory, the frozen Qwen3.5-0.8B head, is the Qwen model's own result
and is written by task 1.7 into release/hf/qwen/results.json, which then gets this table by
running this script with --results release/hf/qwen/results.json.

Order: train_router.py rewrites results.json from nothing, so run this after it (and after
cv_router.py, though either order works).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import meridian as m  # noqa: E402  (wilson)
import train_router as tr  # noqa: E402  (load_rows, check_rows, REPO)
import verify_sources  # noqa: E402  (verify, parse_manifest)

wilson = m.wilson
SOURCES = HERE / "sources"
SOURCES_REL = "release/hf/sources"
RESULTS_PATH = HERE / "bge" / "results.json"
WILSON_TOLERANCE = 0.0006  # the sources print 3 decimals, or 1 decimal in percent

# The rows of the plan's workshop inventory that are baselines, in the plan's order.
INVENTORY = ("bge_head", "bge_calibration", "bge_int8", "bge_attack", "bge_64_labels", "encoders",
             "massive", "qwen3_1.7b", "qwen3_0.6b", "kev", "most_common_route")

MERIDIAN = "Meridian, 200 test messages"
BGE_HEAD = "bge-small-en-v1.5 + logistic head"
NB01 = "notebook01_results.txt"
PROBE36_README, PROBE36_OUT = "probe36_README.md", "probe36_analysis.out"
GGUF = "gguf_levels_results.md"


# ---- spec helpers: what is typed by hand. Lines are found, never typed. ----------------------

def _src(file, quote):
    return {"file": file, "quote": quote}


def _common(id_, inventory, model, setup, task, same_task, kind, note):
    spec = {"id": id_, "inventory": inventory, "model": model, "setup": setup, "task": task,
            "same_task": same_task, "kind": kind}
    if note:
        spec["note"] = note
    return spec


def _count(id_, inventory, model, setup, k, n, k_means, file, quote, *, printed=None, cluster=None,
           also=(), task=MERIDIAN, same_task=True, note=None):
    spec = _common(id_, inventory, model, setup, task, same_task, "count", note)
    spec.update(k=k, n=n, k_means=k_means, source=_src(file, quote), also=[_src(*a) for a in also])
    if printed:
        spec["printed_wilson_95"] = printed
    if cluster:
        spec["cluster_95"] = cluster
    return spec


def _value(id_, inventory, model, setup, values, file, quote, *, also=(), task=MERIDIAN, note=None):
    spec = _common(id_, inventory, model, setup, task, True, "value", note)
    spec.update(values=values, source=_src(file, quote), also=[_src(*a) for a in also])
    return spec


def _draws(id_, inventory, model, setup, draws, n_each, file, quote, *, also=(), note=None):
    spec = _common(id_, inventory, model, setup, MERIDIAN, True, "mean_of_draws", note)
    spec.update(draws=draws, n_each=n_each, source=_src(file, quote), also=[_src(*a) for a in also])
    return spec


def _massive(lang, name, k, printed, readme_quote):
    return _count(
        f"massive_e5_small_{lang}", "massive", "multilingual-e5-small + linear head",
        "trained on all 11,514 labelled utterances of the language, 60 intents", k, 500,
        "utterances right", "probe38_analysis.out",
        f"{lang}-{'US' if lang == 'en' else lang.upper()} | 500 | encoder (full labels) | {k} |",
        printed=printed, task=f"MASSIVE {name}, 500 test utterances (a different task)", same_task=False,
        also=[("probe38_README.md", readme_quote)],
        note="A different task and dataset from Meridian. Context only; no card claims it as a result for the routers.")


_GENERATIVE_NOTE = "Generative model that picks from a closed list of eight routes (llama.cpp json_schema) with no training."
_NB03_T = "temperature fitted on 100 of the 200 calibration messages; the other 100 are kept for the conformal step"

SPEC = [
    # inventory row 1: the bge-small head and its accuracy
    _count("bge_head_test", "bge_head", BGE_HEAD + " (C=1)", "800 training messages, notebook 01 run",
           194, 200, "messages right", NB01,
           "bge-small   C=1      acc 0.970  Wilson [0.936, 0.986]  cluster bootstrap [0.930, 0.995]",
           printed=[0.936, 0.986], cluster=[0.930, 0.995],
           also=[(PROBE36_OUT, "encoder bge-small + LR (C=1): 194/200")],
           note="Cluster interval from the notebook (bootstrap seed 20261030). The packaged model's own run is "
                "under `test` in the same file (seed 0, 93.5 to 99.5)."),
    _value("bge_head_latency_hetzner", "bge_head", BGE_HEAD, "Hetzner CPU, batch 1, 256 tokens, 4 threads, fp32",
           {"median_ms": 35.7, "p95_ms": 44.7}, PROBE36_README,
           "| bge-small + logistic regression | 33.4M | 133 MB (fp32) | 0.48 GB | 35.7 ms (p95 44.7) |"),
    # inventory row 2: calibration and the conformal gate
    _value("bge_ece_notebook03", "bge_calibration", BGE_HEAD, _NB03_T,
           {"ece_10_before": 0.440, "ece_10_after": 0.044}, "notebook03_results.txt",
           "ECE, 10 bins: before 0.440 -> after 0.044"),
    _value("bge_ece_notebook11", "bge_calibration", BGE_HEAD, "temperature fitted on all 200 calibration messages",
           {"ece_10_before": 0.440, "ece_10_after": 0.029, "temperature": 0.25}, "notebook11_results.txt",
           "logistic regression       T =  0.25   ECE before 0.440 -> after 0.029"),
    _count("bge_conformal_coverage", "bge_calibration", BGE_HEAD,
           "split conformal at an error target of 2% (cutoff 0.849 from 100 calibration messages)",
           197, 200, "messages whose true route is in the prediction set", "notebook03_results.txt",
           "coverage 0.985  Wilson [0.957, 0.995]  cluster [0.955, 1.000]",
           printed=[0.957, 0.995], cluster=[0.955, 1.000]),
    _count("bge_conformal_escalated", "bge_calibration", BGE_HEAD,
           "same gate: the prediction set holds more than one route, so the message goes to the slow tier",
           17, 200, "messages escalated", "notebook03_results.txt",
           "act 91.5% (accuracy of those 0.984) | escalate 8.5%"),
    # inventory row 3: int8
    _count("bge_int8_test", "bge_int8", BGE_HEAD + ", int8 linear layers", "dynamic int8 build of the encoder",
           190, 200, "messages right", "notebook06_results.txt",
           "int8: acc 0.950  Wilson [0.910, 0.973]  cluster [0.910, 0.985]",
           printed=[0.910, 0.973], cluster=[0.910, 0.985]),
    _value("bge_int8_minus_fp32", "bge_int8", BGE_HEAD, "int8 against fp32 on the same 200 messages",
           {"difference": -0.020, "cluster_low": -0.045, "cluster_high": 0.000, "int8_only_right": 0,
            "fp32_only_right": 4, "mcnemar_p": 0.125}, "notebook06_results.txt",
           "int8 minus fp32: -0.020  cluster-bootstrap 95% [-0.045, +0.000] | int8-only right 0, fp32-only right 4, exact McNemar p = 0.125"),
    _value("bge_int8_latency", "bge_int8", BGE_HEAD, "laptop CPU, batch 1",
           {"fp32_median_ms": 30.6, "fp32_p95_ms": 52.3, "int8_median_ms": 48.5, "int8_p95_ms": 186.5},
           "notebook06_results.txt",
           "batch 1 latency: fp32 median 30.6 ms, p95 52.3 ms | int8 median 48.5 ms, p95 186.5 ms",
           note="The int8 build is slower than fp32 on this CPU."),
    # inventory row 4: word-substitution attack
    _count("bge_attack_flip", "bge_attack", BGE_HEAD + " behind the conformal gate",
           "word-substitution attack with synonyms from word vectors, up to the query budget in notebook 09",
           120, 180, "attacked messages whose top route changed", "notebook09_results.txt",
           "120/180 = 0.667 (Wilson 95%: 0.595 to 0.731)  cluster 95%: 0.576 to 0.757",
           printed=[0.595, 0.731], cluster=[0.576, 0.757],
           task="Meridian, the 180 test messages the gate answers correctly alone",
           note="The 180 are the messages the gate gets right without an attack."),
    # inventory row 5: few labels
    _draws("bge_64_labels", "bge_64_labels", BGE_HEAD, "8 labelled messages per route (64), distinct scenarios, 5 seeds",
           [183, 172, 184, 187, 176], 200, "probe41_results.json",
           '"8": {"max": [130, 136, 139, 134, 125], "top3": [159, 150, 161, 150, 139], '
           '"proto": [179, 172, 178, 180, 169], "lr": [183, 172, 184, 187, 176]}',
           also=[("probe41_README.md", "| 8 | 66.4% | 75.9% | 87.8% | 90.2% |")]),
    # inventory row 6: the other two encoders
    _count("modernbert_lr_test", "encoders", "ModernBERT-base + logistic head (C=100)", "800 training messages, notebook 01",
           185, 200, "messages right", NB01,
           "modernbert  C=100    acc 0.925  Wilson [0.880, 0.954]  cluster bootstrap [0.885, 0.960]",
           printed=[0.880, 0.954], cluster=[0.885, 0.960],
           also=[(PROBE36_README, "| ModernBERT-base + logistic regression (notebook 01) | 185 |")]),
    _count("lfm25_enc_lr_test", "encoders", "LFM2.5-Encoder-230M + logistic head (C=10)", "800 training messages, notebook 01",
           185, 200, "messages right", NB01,
           "lfm2.5-enc  C=10     acc 0.925  Wilson [0.880, 0.954]  cluster bootstrap [0.865, 0.975]",
           printed=[0.880, 0.954], cluster=[0.865, 0.975],
           also=[(PROBE36_README, "| LFM2.5-Encoder-230M + logistic regression (notebook 01) | 185 |")],
           note="Licence on the Hub is 'other'; the model is a comparison row and is not published."),
    # inventory row 7: MASSIVE, one row per language
    _massive("en", "English", 427, [0.820, 0.882], "| English | 85.4% (82.0 to 88.2) |"),
    _massive("de", "German", 420, [0.805, 0.870], "| German | 84.0% (80.5 to 87.0) |"),
    _massive("fr", "French", 428, [0.823, 0.884], "| French | 85.6% (82.3 to 88.4) |"),
    _massive("es", "Spanish", 433, [0.833, 0.893], "| Spanish | 86.6% (83.3 to 89.3) |"),
    _massive("it", "Italian", 421, [0.807, 0.871], "| Italian | 84.2% (80.7 to 87.1) |"),
    # inventory rows 8 and 9: Qwen3 generative
    _count("qwen3_1.7b_q4_k_m_test", "qwen3_1.7b", "Qwen3-1.7B generative, Q4_K_M GGUF",
           "llama.cpp, closed list of 8 routes, no training", 152, 200, "messages right", GGUF,
           "| Qwen3-1.7B Q4_K_M | 4-bit | 1.28 | 18.38 | 152 (76.0%) | 69.6 to 81.4% |",
           printed=[0.696, 0.814], note=_GENERATIVE_NOTE),
    _count("qwen3_0.6b_f16_test", "qwen3_0.6b", "Qwen3-0.6B generative, F16 GGUF",
           "llama.cpp, closed list of 8 routes, no training", 82, 200, "messages right", GGUF,
           "| Qwen3-0.6B F16 | 16-bit | 1.51 | 21.59 | 82 (41.0%) | 34.4 to 47.9% |",
           printed=[0.344, 0.479], note=_GENERATIVE_NOTE),
    _count("qwen3_0.6b_q8_0_test", "qwen3_0.6b", "Qwen3-0.6B generative, Q8_0 GGUF",
           "llama.cpp, closed list of 8 routes, no training", 79, 200, "messages right", GGUF,
           "| Qwen3-0.6B Q8_0 | 8-bit | 0.8 | 31.97 | 79 (39.5%) | 33.0 to 46.4% |",
           printed=[0.330, 0.464], note=_GENERATIVE_NOTE),
    _count("qwen3_0.6b_q4_k_m_test", "qwen3_0.6b", "Qwen3-0.6B generative, Q4_K_M GGUF",
           "llama.cpp, closed list of 8 routes, no training", 76, 200, "messages right", GGUF,
           "| Qwen3-0.6B Q4_K_M | 4-bit | 0.48 | 42.56 | 76 (38.0%) | 31.6 to 44.9% |",
           printed=[0.316, 0.449], note=_GENERATIVE_NOTE),
    # inventory row 10: Kev (not published)
    _count("kev_0.8b_test", "kev", "Kev-0.8B (Qwen3.5-0.8B-Base + LoRA and pointer head), not published",
           "tuned on the 800 training messages, one epoch, one seed, bf16 on the Hetzner CPU",
           185, 200, "messages right", PROBE36_OUT,
           "Arm A: 185/200 = 0.925  Wilson [0.880, 0.954]  cluster bootstrap [0.865, 0.970]",
           printed=[0.880, 0.954], cluster=[0.865, 0.970],
           also=[(PROBE36_README, "| Kev-0.8B fine-tuned on 800 messages (this probe) | 185 | 92.5% (88.0 to 95.4) |")]),
    _value("kev_0.8b_latency", "kev", "Kev-0.8B, not published", "Hetzner CPU, bf16, one request at a time",
           {"median_s": 6.46, "p95_s": 6.85}, PROBE36_OUT, "latency per request: median 6.46 s, p95 6.85 s"),
]


# ---- locate and build ------------------------------------------------------------------------

def locate(path: Path, quote: str) -> int:
    """The 1-based line of `path` that holds `quote`. Raises unless exactly one line does."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"source file not found: {path}")
    hits = [i for i, line in enumerate(path.read_text().splitlines(), 1) if quote in line]
    if not hits:
        raise ValueError(f"quote not found in {path.name}: {quote!r}")
    if len(hits) > 1:
        raise ValueError(f"quote is on {len(hits)} lines of {path.name} (lines {hits}): {quote!r}")
    return hits[0]


def most_common_route(rows: list[dict]) -> dict:
    """The score of always answering with the most common training route, on the test messages.
    A tie is broken by route name; `k_by_tied_route` shows that every tied choice is reported."""
    train = Counter(r["label"] for r in rows if r["split"] == "train")
    test = Counter(r["label"] for r in rows if r["split"] == "test")
    if not train:
        raise ValueError("no training rows, so there is no most common route")
    if not test:
        raise ValueError("no test rows to score")
    top = max(train.values())
    tied = sorted(route for route, c in train.items() if c == top)
    by_route = {route: test.get(route, 0) for route in tied}
    return {"route": tied[0], "k": by_route[tied[0]], "n": sum(test.values()), "tied": tied,
            "k_by_tied_route": by_route}


def _located(spec_src: dict, sources_dir: Path) -> dict:
    name = spec_src["file"]
    return {"file": f"{SOURCES_REL}/{name}", "line": locate(Path(sources_dir) / name, spec_src["quote"]),
            "quote": spec_src["quote"]}


def _interval(k: int, n: int) -> list[float]:
    lo, hi = wilson(k, n)
    return [round(float(lo), 4), round(float(hi), 4)]


def _record(spec: dict, sources_dir: Path) -> dict:
    rec = {key: spec[key] for key in ("id", "inventory", "model", "setup", "task", "same_task", "kind")}
    kind = spec["kind"]
    if kind == "count":
        k, n = spec["k"], spec["n"]
        rec.update(k=k, n=n, k_means=spec["k_means"], accuracy=k / n, wilson_95=_interval(k, n))
        for key in ("printed_wilson_95", "cluster_95"):
            if key in spec:
                rec[key] = list(spec[key])
    elif kind == "value":
        rec["values"] = dict(spec["values"])
    elif kind == "mean_of_draws":
        d, n = list(spec["draws"]), spec["n_each"]
        rec.update(draws=d, n_each=n, mean_accuracy=sum(d) / (len(d) * n),
                   min_accuracy=min(d) / n, max_accuracy=max(d) / n)
    else:
        raise ValueError(f"{spec['id']}: unknown kind {kind!r}")
    rec["source"] = _located(spec["source"], sources_dir)
    if spec.get("also"):
        rec["also"] = [_located(a, sources_dir) for a in spec["also"]]
    if "note" in spec:
        rec["note"] = spec["note"]
    return rec


def _majority_record(rows: list[dict]) -> dict:
    got = most_common_route(rows)
    k, n = got["k"], got["n"]
    return {
        "id": "most_common_route_test", "inventory": "most_common_route",
        "model": "always answer with the most common training route", "task": MERIDIAN, "same_task": True,
        "setup": "training split: 100 messages for each of the eight routes, so every route is the most common; "
                 "the first by name is used and all eight give the same score",
        "kind": "count", "k": k, "n": n, "k_means": "test messages whose route is the predicted one",
        "accuracy": k / n, "wilson_95": _interval(k, n), "route": got["route"], "tied": got["tied"],
        "k_by_tied_route": got["k_by_tied_route"],
        "source": {"file": f"{SOURCES_REL}/meridian_triage.jsonl", "derived_by": "most_common_route"},
        "note": "Computed from the data, not read from a file. The floor every router must beat.",
    }


def build_table(sources_dir: Path, rows: list[dict]) -> list[dict]:
    """The measurements, each with its source line found by searching for the quoted string."""
    table = [_record(spec, sources_dir) for spec in SPEC]
    table.append(_majority_record(rows))
    return table


# ---- check -----------------------------------------------------------------------------------

def _check_source(src: dict, sources_dir: Path, listed: set, where: str) -> list[str]:
    name = Path(src.get("file", "")).name
    if not src.get("file", "").startswith(SOURCES_REL + "/"):
        return [f"{where}: source {src.get('file')!r} is not under {SOURCES_REL}/"]
    path = Path(sources_dir) / name
    if not path.is_file():
        return [f"{where}: source {src['file']} does not exist"]
    problems = []
    if name not in listed:
        problems.append(f"{where}: {name} is not listed in the manifest")
    if "derived_by" in src:
        return problems
    lines = path.read_text().splitlines()
    line = src.get("line")
    if not isinstance(line, int) or line < 1 or line > len(lines):
        problems.append(f"{where}: line {line} is past the end of {name} ({len(lines)} lines)")
    elif src.get("quote") not in lines[line - 1]:
        problems.append(f"{where}: the quote is not on line {line} of {name}")
    return problems


def _check_count(rec: dict) -> list[str]:
    id_, k, n = rec["id"], rec.get("k"), rec.get("n")
    if not (isinstance(k, int) and isinstance(n, int) and n > 0 and 0 <= k <= n):
        return [f"{id_}: {k} right of {n} is not a valid count"]
    problems = []
    if abs(rec.get("accuracy", -1) - k / n) > 1e-9:
        problems.append(f"{id_}: accuracy {rec.get('accuracy')} is not {k}/{n}")
    lo, hi = wilson(k, n)
    stored = rec.get("wilson_95")
    if not stored or abs(stored[0] - lo) > 1e-4 or abs(stored[1] - hi) > 1e-4:
        problems.append(f"{id_}: stored Wilson interval {stored} is not the interval of {k}/{n} "
                        f"({lo:.4f}, {hi:.4f})")
    printed = rec.get("printed_wilson_95")
    if printed and (abs(printed[0] - lo) > WILSON_TOLERANCE or abs(printed[1] - hi) > WILSON_TOLERANCE):
        problems.append(f"{id_}: the source printed {printed} but {k}/{n} gives ({lo:.3f}, {hi:.3f})")
    cluster = rec.get("cluster_95")
    if cluster and not (cluster[0] <= k / n <= cluster[1]):
        problems.append(f"{id_}: cluster interval {cluster} does not contain {k}/{n}")
    return problems


def _check_draws(rec: dict) -> list[str]:
    d, n = rec.get("draws"), rec.get("n_each")
    if not d or not isinstance(n, int) or n <= 0 or any(not (0 <= x <= n) for x in d):
        return [f"{rec['id']}: draws {d} of {n} are not valid counts"]
    problems = []
    if abs(rec.get("mean_accuracy", -1) - sum(d) / (len(d) * n)) > 1e-9:
        problems.append(f"{rec['id']}: mean_accuracy does not match the draws")
    return problems


def check_table(table: list[dict], sources_dir: Path = SOURCES, rows: list[dict] | None = None) -> list[str]:
    """One sentence per problem; an empty list means every row has a source that exists, the quoted
    text is on the cited line, the counts and intervals agree, and every inventory row is covered.
    With `rows`, the most-common-route row is recomputed from the data."""
    sources_dir = Path(sources_dir)
    if not table:
        return ["the baselines table is empty"]
    problems = []
    manifest = sources_dir / "MANIFEST.md"
    problems += [f"sources: {p}" for p in verify_sources.verify(manifest)]
    listed = {r["file"] for r in verify_sources.parse_manifest(manifest.read_text())} if manifest.is_file() else set()
    seen = Counter(rec.get("id") for rec in table)
    problems += [f"duplicate id {i}" for i, c in seen.items() if c > 1]
    for rec in table:
        id_ = rec.get("id", "?")
        kind = rec.get("kind")
        if kind == "count":
            problems += _check_count(rec)
        elif kind == "mean_of_draws":
            problems += _check_draws(rec)
        elif kind == "value":
            if not rec.get("values"):
                problems.append(f"{id_}: a value row needs `values`")
        else:
            problems.append(f"{id_}: unknown kind {kind!r}")
        src = rec.get("source")
        if not isinstance(src, dict):
            problems.append(f"{id_}: no source")
            continue
        problems += _check_source(src, sources_dir, listed, id_)
        for extra in rec.get("also", []):
            problems += _check_source(extra, sources_dir, listed, id_)
        if rows is not None and src.get("derived_by") == "most_common_route":
            want = most_common_route(rows)
            if (rec.get("k"), rec.get("n")) != (want["k"], want["n"]):
                problems.append(f"{id_}: table says {rec.get('k')} of {rec.get('n')} but the data gives "
                                f"{want['k']} of {want['n']}")
    have = {rec.get("inventory") for rec in table}
    problems += [f"inventory row {key!r} has no measurement" for key in INVENTORY if key not in have]
    return problems


# ---- results.json ----------------------------------------------------------------------------

def read_results(path: Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"results file not found: {path}")
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        raise ValueError(f"{path} is not valid JSON: {e}") from e
    if not isinstance(data, dict):
        raise ValueError(f"{path} must hold a JSON object, not {type(data).__name__}")
    return data


def add_baselines(path: Path, table: list[dict]) -> None:
    """Set the `baselines` key and keep every other key. Written to a temporary file first, so a
    failure leaves the original untouched."""
    path = Path(path)
    data = read_results(path)
    data["baselines"] = table
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _line(rec: dict) -> str:
    src = rec["source"]
    where = f"{src['file']}:{src['line']}" if "line" in src else f"{src['file']} (computed)"
    if rec["kind"] == "count":
        lo, hi = rec["wilson_95"]
        what = f"{rec['k']}/{rec['n']} = {rec['accuracy']:.3f} (Wilson {lo:.3f} to {hi:.3f})"
    elif rec["kind"] == "mean_of_draws":
        what = (f"mean {rec['mean_accuracy']:.3f} of {len(rec['draws'])} draws "
                f"({rec['min_accuracy']:.3f} to {rec['max_accuracy']:.3f})")
    else:
        what = ", ".join(f"{k} {v}" for k, v in rec["values"].items())
    return f"row {rec['id']}  {what}  {where}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sources", type=Path, default=SOURCES,
                    help="folder with MANIFEST.md, meridian_triage.jsonl and the cited sources")
    ap.add_argument("--results", type=Path, default=RESULTS_PATH)
    a = ap.parse_args(argv)
    try:
        results = read_results(a.results)
    except (FileNotFoundError, ValueError) as e:
        print(f"baselines: {e}", file=sys.stderr)
        return 1
    try:
        rows = tr.load_rows(a.sources / "meridian_triage.jsonl", a.sources / "MANIFEST.md")
        tr.check_rows(rows)
        table = build_table(a.sources, rows)
        problems = check_table(table, a.sources, rows)
        if problems:
            raise ValueError("the table does not check: " + "; ".join(problems))
        if results.get("model", {}).get("repo") == tr.REPO and "test" in results:
            row = next(r for r in table if r["id"] == "bge_head_test")
            own = results["test"]
            if (own["k"], own["n"]) != (row["k"], row["n"]):
                raise ValueError(f"{a.results} says {own['k']} of {own['n']} right for the bge head but the "
                                 f"table (notebook 01) says {row['k']} of {row['n']}")
    except (RuntimeError, ValueError, FileNotFoundError, KeyError) as e:
        print(f"baselines: {e!r}" if isinstance(e, KeyError) else f"baselines: {e}", file=sys.stderr)
        return 1
    for rec in table:
        print(_line(rec), flush=True)
    add_baselines(a.results, table)
    print(f"baselines: {len(table)} rows written to {a.results}; every source exists, every quote is on its "
          f"line, every count matches its interval", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
