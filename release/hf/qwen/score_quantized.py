"""Score the int8 features of model A and add the `quantization` block to results.json (task 1.8 of docs/hf_release_plan.md).

    .venv/bin/python release/hf/qwen/score_quantized.py [--rows P] [--manifest P] [--fp32-features P]
        [--int8-features P] [--head P] [--results P] [--run-json P] [--test-predictions P]

The rule is in release/hf/qwen/PROTOCOL.md under Outcome ("task 1.8 pre-registration"). The float32 reference is the
primary head of task 1.7 on the float32 features (181 of 200). Two heads are scored once on the 200 test messages:
  head unchanged   head.safetensors (`coef`, `sigma`) applied to the int8 `last` vectors
  head refit       the procedure of task 1.7 repeated on the 800 int8 training vectors
Each is compared with the reference by a paired cluster bootstrap (per-message difference of 0/1 correctness,
whole scenarios resampled over the 40 test scenarios, seed 0, 5,000 resamples) and judged by itself against the
publishing rule. Nothing here loads Qwen weights, so any machine can run it.

Only the `quantization` key of results.json is written. Run it after fit_head.py (which rewrites results.json from
nothing) and after baselines.py. A second run gives a byte-identical file.
"""
from __future__ import annotations

import argparse
import json
import math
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

import extract_features as ef  # noqa: E402  (validate_features, cosines)
import fit_head as fh  # noqa: E402  (run_split, load_features)
import meridian as m  # noqa: E402  (ROUTES, ROUTE_ID, cluster_ids, cluster_bootstrap_ci)
import train_router as tr  # noqa: E402  (load_rows, check_rows, _score, N_BOOT, BOOT_SEED)

SOURCES = HF / "sources"
ROWS_PATH = SOURCES / "meridian_triage.jsonl"
MANIFEST_PATH = SOURCES / "MANIFEST.md"
FP32_FEATURES_PATH = SOURCES / "qwen_features.npz"
INT8_FEATURES_PATH = SOURCES / "qwen_features_int8.npz"
HEAD_PATH = HERE / "head.safetensors"
RESULTS_PATH = HERE / "results.json"
RUN_JSON_PATH = HERE / "quantize_run.json"
TEST_PREDICTIONS_PATH = HERE / "test_predictions.json"

# The publishing rule of PROTOCOL.md (task 1.8 pre-registration). Points are percentage points of accuracy.
MAX_LOSS_POINTS = 2.0              # loss must be under this
PLAN_FLOOR_POINTS = -4.5           # the plan as written: interval lower end above this
NOTEBOOK06_FLOOR_POINTS = -3.0     # notebook 06's target: interval lower end at or above this; stricter, so it decides
AGREEMENT_TARGET = 0.97            # notebook 06's other int8 target; reported, never decides
ROUND = 9                          # compare after rounding, so 0.97 - 1.0 cannot flip a boundary on its last bit
VARIANTS = ("head_unchanged", "head_refit")
LABEL = {"head_unchanged": "head unchanged", "head_refit": "head refit"}


# ---- statistics ------------------------------------------------------------------------------

def mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact McNemar p from the two discordant counts: min(1, 2 * P(X <= min(b, c))), X ~ Binomial(b + c, 1/2)."""
    n = int(b) + int(c)
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1))
    return float(min(1.0, 2 * tail / 2 ** n))


def paired_difference(ok_fp32, ok_int8, clusters, n_boot: int = tr.N_BOOT, seed: int = tr.BOOT_SEED) -> dict:
    """int8 minus float32 correctness over the same messages, with a cluster bootstrap on the per-message difference."""
    ok_fp32, ok_int8, clusters = np.asarray(ok_fp32, bool), np.asarray(ok_int8, bool), np.asarray(clusters)
    if not (len(ok_fp32) == len(ok_int8) == len(clusters)):
        raise ValueError(f"paired arrays must have one length, got {len(ok_fp32)}, {len(ok_int8)} and {len(clusters)}")
    n = len(ok_fp32)
    if n == 0:
        raise ValueError("no messages to compare")
    diff = ok_int8.astype(float) - ok_fp32.astype(float)
    lo, hi = m.cluster_bootstrap_ci(diff, clusters, n_boot, seed)
    k_fp, k_q = int(ok_fp32.sum()), int(ok_int8.sum())
    fp_only, q_only = int((ok_fp32 & ~ok_int8).sum()), int((~ok_fp32 & ok_int8).sum())
    return {"n": n, "k_fp32": k_fp, "k_int8": k_q, "difference": (k_q - k_fp) / n,
            "difference_points": 100.0 * (k_q - k_fp) / n, "cluster_ci": [float(lo), float(hi)],
            "cluster_ci_points": [100.0 * float(lo), 100.0 * float(hi)],
            "fp32_only_right": fp_only, "int8_only_right": q_only, "mcnemar_exact_p": mcnemar_exact_p(fp_only, q_only),
            "bootstrap": {"seed": seed, "n_boot": n_boot, "unit": "route:scenario",
                          "n_clusters": int(len(np.unique(clusters)))}}


def gate_verdict(k_fp: int, k_q: int, n: int, ci_low: float) -> dict:
    """The publishing rule of PROTOCOL.md for one head variant. `ci_low` is the lower end of the paired interval
    as a fraction (-0.03 is -3.0 points)."""
    loss = round(100.0 * (k_fp - k_q) / n, ROUND)
    low = round(100.0 * ci_low, ROUND)
    loss_ok = loss < MAX_LOSS_POINTS
    plan_ok = low > PLAN_FLOOR_POINTS
    nb_ok = low >= NOTEBOOK06_FLOOR_POINTS
    out = {"loss_points": loss, "ci_low_points": low, "loss_under_2_points": bool(loss_ok),
           "plan_floor_met": bool(plan_ok), "notebook06_floor_met": bool(nb_ok),
           "meets_plan_as_written": bool(loss_ok and plan_ok), "publishable": bool(loss_ok and plan_ok and nb_ok)}
    if out["publishable"]:
        out["sentence"] = (f"The variant passes: the loss of {loss:.1f} points is under {MAX_LOSS_POINTS:.1f}, and the lower end "
                           f"of the paired interval, {low:.1f} points, is above {PLAN_FLOOR_POINTS:.1f} and at or above "
                           f"{NOTEBOOK06_FLOOR_POINTS:.1f}.")
    else:
        failed = []
        if not loss_ok:
            failed.append(f"the loss of {loss:.1f} points is not under {MAX_LOSS_POINTS:.1f}")
        if not plan_ok:
            failed.append(f"the lower end of the paired interval, {low:.1f} points, is not above {PLAN_FLOOR_POINTS:.1f}")
        if not nb_ok:
            failed.append(f"the lower end of the paired interval, {low:.1f} points, is under {NOTEBOOK06_FLOOR_POINTS:.1f}")
        out["sentence"] = "The variant fails: " + "; ".join(failed) + "."
    return out


# ---- the head --------------------------------------------------------------------------------

def load_head(path: Path):
    """(coef 8 x D, sigma D, temperature) from head.safetensors, as float64."""
    from safetensors.numpy import load_file

    if not Path(path).is_file():
        raise FileNotFoundError(f"head file not found: {path}")
    arrays = load_file(str(path))
    missing = [k for k in ("coef", "sigma", "temperature") if k not in arrays]
    if missing:
        raise ValueError(f"{path} has no array(s): {', '.join(missing)}")
    return (arrays["coef"].astype(np.float64), arrays["sigma"].astype(np.float64),
            float(np.asarray(arrays["temperature"]).reshape(-1)[0]))


def head_scores(coef, sigma, X) -> np.ndarray:
    """Logits of the bias-free head: (X / sigma) @ coef.T, in float64."""
    return (np.asarray(X, dtype=np.float64) / sigma) @ coef.T


def head_predictions(coef, sigma, X) -> np.ndarray:
    return head_scores(coef, sigma, X).argmax(axis=1)


# ---- the block -------------------------------------------------------------------------------

def _rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return Path(path).name


def _agreement(pred_a, pred_b) -> float:
    return float((np.asarray(pred_a) == np.asarray(pred_b)).mean())


def build_quantization(rows, fp_last, q_last, coef, sigma, results: dict, run: dict, *, int8_path: Path,
                       fp32_path: Path, run_json_path: Path, int8_sha: str, fp32_sha: str, test_predictions: list[dict],
                       log=None) -> dict:
    """The `quantization` block for results.json. Raises ValueError on any inconsistency between the inputs."""
    say = log or (lambda line: None)
    split = np.array([r["split"] for r in rows])
    te = split == "test"
    y = np.array([m.ROUTE_ID[r["label"]] for r in rows])[te]
    clusters = m.cluster_ids(rows)[te]
    n = int(te.sum())
    if "test" not in results or "k" not in results.get("test", {}):
        raise ValueError("results.json has no `test` block: run fit_head.py first")

    pred_fp = head_predictions(coef, sigma, fp_last[te])
    ok_fp = pred_fp == y
    k_fp = int(ok_fp.sum())
    if k_fp != results["test"]["k"]:
        raise ValueError(f"the head on the float32 features gets {k_fp} of {n} right but results.json says "
                         f"{results['test']['k']}: the head file and results.json do not belong together")
    test_ids = [r["id"] for r, t in zip(rows, te) if t]
    stored = [(p["id"], p["pred"]) for p in test_predictions]
    ours = list(zip(test_ids, [m.ROUTES[i] for i in pred_fp]))
    if stored != ours:
        bad = sum(a != b for a, b in zip(stored, ours)) + abs(len(stored) - len(ours))
        raise ValueError(f"the head on the float32 features disagrees with test_predictions.json on {bad} message(s)")
    say(f"float32 reference: the head on the float32 features gets {k_fp}/{n} right and matches test_predictions.json "
        f"on all {n} messages")

    cos = ef.cosines(fp_last, q_last)
    rel_err = np.linalg.norm(q_last.astype(np.float64) - fp_last, axis=1) / np.linalg.norm(fp_last.astype(np.float64), axis=1)
    feature_agreement = {"messages": int(len(cos)), "cosine_median": float(np.median(cos)), "cosine_min": float(cos.min()),
                         "cosine_mean": float(cos.mean()), "cosine_median_test": float(np.median(cos[te])),
                         "relative_l2_error_median": float(np.median(rel_err)),
                         "relative_l2_error_max": float(rel_err.max()),
                         "note": "int8 `last` against the saved float32 `last`, same message, all 1,200 rows"}

    variants = {}
    # head unchanged
    z_q = head_scores(coef, sigma, q_last[te])
    test_u, pred_u = tr._score(z_q, y, clusters)
    ok_u = pred_u == y
    diff_u = paired_difference(ok_fp, ok_u, clusters)
    variants["head_unchanged"] = {
        "description": "the float32-trained head of task 1.7 (head.safetensors) applied to the int8 `last` vectors",
        "test": test_u, "difference_from_fp32": diff_u, "agreement_with_fp32": _agreement(pred_fp, pred_u),
        "gate": gate_verdict(k_fp, int(ok_u.sum()), n, diff_u["cluster_ci"][0])}
    # head refit
    res_r, _, z_r = fh.run_split(rows, q_last)
    pred_r = z_r.argmax(axis=1)
    ok_r = pred_r == y
    diff_r = paired_difference(ok_fp, ok_r, clusters)
    variants["head_refit"] = {
        "description": "the head procedure of task 1.7 repeated on the 800 int8 training vectors (C and temperature on "
                       "the 200 calibration messages)",
        "head": res_r["head"], "test": res_r["test"], "calibration_quality": res_r["calibration_quality"],
        "difference_from_fp32": diff_r, "agreement_with_fp32": _agreement(pred_fp, pred_r),
        "gate": gate_verdict(k_fp, int(ok_r.sum()), n, diff_r["cluster_ci"][0])}

    for name in VARIANTS:
        v = variants[name]
        d, t, g = v["difference_from_fp32"], v["test"], v["gate"]
        say(f"{LABEL[name]}: int8 {t['k']}/{t['n']} = {t['accuracy']:.3f}  Wilson {t['wilson'][0]:.3f} to {t['wilson'][1]:.3f}  "
            f"cluster {t['cluster_ci'][0]:.3f} to {t['cluster_ci'][1]:.3f}  macro-F1 {t['macro_f1']:.3f}")
        say(f"  difference from float32 {d['difference_points']:+.1f} points ({k_fp} -> {t['k']}), paired cluster interval "
            f"{d['cluster_ci_points'][0]:+.1f} to {d['cluster_ci_points'][1]:+.1f}; float32-only right {d['fp32_only_right']}, "
            f"int8-only right {d['int8_only_right']}, McNemar p {d['mcnemar_exact_p']:.3f}; same route on "
            f"{100 * v['agreement_with_fp32']:.1f}% of messages")
        say(f"  {g['sentence']}")

    ok = {name: variants[name]["gate"]["publishable"] for name in VARIANTS}
    if ok["head_unchanged"] and ok["head_refit"]:
        publish, decision = "head_unchanged", ("Both variants pass. By the rule written before the run the head unchanged is "
                                                "the eligible variant, so the quantized backbone reuses the float32 score weights.")
    elif ok["head_unchanged"]:
        publish, decision = "head_unchanged", "Only the head unchanged passes, so it is the eligible variant."
    elif ok["head_refit"]:
        publish, decision = "head_refit", "Only the head refit passes, so it is the eligible variant."
    else:
        publish, decision = None, ("No variant passes. No variant is published, and the model card quotes these numbers "
                                   "as a row beside the float32 result.")
    say(f"decision: {decision}")

    fpr, q8r, full = run["fp32_reference"], run["int8_reference"], run["full_run"]
    cost = results.get("cost", {})
    fp_full = cost.get("seconds_per_message")
    speed = {
        "messages_in_same_process_comparison": fpr["messages"],
        "fp32_seconds_per_message_same_process": fpr["seconds_per_message"],
        "int8_seconds_per_message_same_process": q8r["seconds_per_message"],
        "fp32_features_per_second_same_process": 1.0 / fpr["seconds_per_message"],
        "int8_features_per_second_same_process": 1.0 / q8r["seconds_per_message"],
        "int8_speed_over_fp32_same_process": fpr["seconds_per_message"] / q8r["seconds_per_message"],
        "int8_seconds_per_message_full_run": full["seconds_per_message"],
        "int8_features_per_second": full["features_per_second"],
        "fp32_seconds_per_message_task_1_6_full_run": fp_full,
        "fp32_features_per_second_task_1_6_full_run": (1.0 / fp_full) if fp_full else None,
        "int8_speed_over_fp32_full_runs": (fp_full / full["seconds_per_message"]) if fp_full else None,
        "note": "The same-process figures time the same 10 messages after one warm-up pass each, with the same load on the "
                "machine. The full-run comparison is between two separate runs (task 1.6 and this one).",
    }
    memory = dict(run["memory"])
    readings = [memory[k] for k in ("anon_after_load_mb", "anon_after_quantize_mb", "anon_peak_sampled_mb", "anon_end_mb")
                if k in memory]
    memory["anon_peak_sampled_mb"] = max(readings)   # the maximum of every reading in the run file, whatever the run file's own field says
    memory["fp32_peak_rss_mb_task_1_6"] = cost.get("peak_rss_mb")
    memory["note"] = ("vm_hwm_mb is the peak resident size of the process and includes the memory-mapped checkpoint and the "
                      "float32 load that precedes quantization. The anonymous figures leave the mapped file out. "
                      "anon_after_trim_mb is the anonymous memory after malloc_trim(0) handed the freed float32 weights back, "
                      "so it is the size of the int8 model itself. avail_min_mb is the lowest available memory during the "
                      "1,200-message extraction; the float32 load before it left about 2.0 GB available.")
    say(f"speed: float32 {speed['fp32_features_per_second_same_process']:.2f} features/s, int8 "
        f"{speed['int8_features_per_second_same_process']:.2f} features/s in one process (int8 is "
        f"{speed['int8_speed_over_fp32_same_process']:.2f}x float32); full run {speed['int8_features_per_second']:.2f} features/s")
    trimmed = f", {memory['anon_after_trim_mb']:.0f} MB after malloc_trim" if "anon_after_trim_mb" in memory else ""
    say(f"memory: peak resident {memory['vm_hwm_mb']:.0f} MB, anonymous {memory['anon_after_load_mb']:.0f} MB after load, "
        f"{memory['anon_after_quantize_mb']:.0f} MB after quantizing{trimmed}, {memory['anon_end_mb']:.0f} MB at the end")

    return {
        "task": "1.8 of docs/hf_release_plan.md",
        "protocol": "release/hf/qwen/PROTOCOL.md, Outcome, task 1.8 pre-registration (committed before any int8 feature existed)",
        "post_hoc": False,
        "method": {"function": "torch.ao.quantization.quantize_dynamic", "dtype": "qint8",
                   "scope": "every nn.Linear of model.model.language_model; the vision tower and `score` stay float32",
                   **{k: run["quantization"][k] for k in ("engine", "linear_before", "linear_replaced") if k in run["quantization"]},
                   "machine": run["machine"], "threads": run["threads"], "batch_size": run["batch_size"],
                   "torch": run["torch"]},
        "features": {"file": _rel(int8_path), "sha256": int8_sha, "fp32_file": _rel(fp32_path), "fp32_sha256": fp32_sha,
                     "run_json": _rel(run_json_path)},
        "fp32_reference": {"head": "head.safetensors on the float32 features (task 1.7)", "k": k_fp, "n": n,
                           "accuracy": k_fp / n, "matches": "test_predictions.json on every test message"},
        "fp32_reproduction": run["fp32_reference"],
        "feature_agreement": feature_agreement,
        "variants": variants,
        "gate": {"rule": {"max_loss_points_exclusive": MAX_LOSS_POINTS, "plan_floor_points_exclusive": PLAN_FLOOR_POINTS,
                          "notebook06_floor_points_inclusive": NOTEBOOK06_FLOOR_POINTS,
                          "agreement_reported_target": AGREEMENT_TARGET, "rounding_decimals": ROUND,
                          "tie_rule": "if both variants pass, the head unchanged ships",
                          "source": "PROTOCOL.md task 1.8 pre-registration"},
                 "publish_variant": publish, "decision": decision},
        "speed": speed,
        "memory": memory,
    }


# ---- command line ----------------------------------------------------------------------------

def _write_json(path: Path, obj: dict) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rows", type=Path, default=ROWS_PATH)
    ap.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    ap.add_argument("--fp32-features", type=Path, default=FP32_FEATURES_PATH)
    ap.add_argument("--int8-features", type=Path, default=INT8_FEATURES_PATH)
    ap.add_argument("--head", type=Path, default=HEAD_PATH)
    ap.add_argument("--results", type=Path, default=RESULTS_PATH)
    ap.add_argument("--run-json", type=Path, default=RUN_JSON_PATH)
    ap.add_argument("--test-predictions", type=Path, default=TEST_PREDICTIONS_PATH)
    a = ap.parse_args(argv)

    def say(line: str) -> None:
        print(line, flush=True)

    t0 = time.perf_counter()
    try:
        rows = tr.load_rows(a.rows, a.manifest)
        tr.check_rows(rows)
        for path in (a.results, a.run_json, a.test_predictions):
            if not Path(path).is_file():
                raise FileNotFoundError(f"file not found: {path}")
        results = json.loads(Path(a.results).read_text())
        run = json.loads(Path(a.run_json).read_text())
        fp_last, _, fp_sha = fh.load_features(a.fp32_features, rows)
        q_last, _, q_sha = fh.load_features(a.int8_features, rows)
        if run.get("features_sha256") != q_sha:
            raise ValueError(f"{_rel(a.run_json)} was written for features with sha256 "
                             f"{str(run.get('features_sha256'))[:12]}, but {Path(a.int8_features).name} has {q_sha[:12]}")
        coef, sigma, _ = load_head(a.head)
        predictions = json.loads(Path(a.test_predictions).read_text())
        say(f"data ok: {len(rows)} rows; float32 features sha256 {fp_sha[:12]}, int8 features sha256 {q_sha[:12]}; "
            f"head {coef.shape}")
        block = build_quantization(rows, fp_last, q_last, coef, sigma, results, run, int8_path=a.int8_features,
                                   fp32_path=a.fp32_features, run_json_path=a.run_json, int8_sha=q_sha, fp32_sha=fp_sha,
                                   test_predictions=predictions, log=say)
    except (RuntimeError, ValueError, FileNotFoundError, KeyError) as e:
        print(f"score_quantized: {e}", file=sys.stderr)
        return 1
    results["quantization"] = block
    _write_json(a.results, results)
    say(f"wrote the `quantization` key of {a.results}  ({time.perf_counter() - t0:.1f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
