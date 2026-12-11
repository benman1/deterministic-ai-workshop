"""Latency of the fp32 and int8 (dynamic) bge-small encoder, one message at a time, with raw times kept.
Alternates the two versions message by message so load drift hits both equally.
Prints mean with a bootstrap 95% interval, median with the interquartile range, and the paired difference.
Run when the machine is quiet:  .venv/bin/python encoder_latency_probe.py
"""
import json, time, os
import numpy as np, torch
from pathlib import Path
import meridian as m
r03 = json.loads(Path("data/results/03_calibration_and_conformal.json").read_text()); ENC = r03["encoder"]
te = m.load("test"); texts, _ = m.texts_labels(te)
torch.set_num_threads(4)
tok, fp = m.load_encoder(ENC); q = torch.quantization.quantize_dynamic(fp, {torch.nn.Linear}, dtype=torch.qint8)
N, REPS = 100, 5
items = texts[:N]
for t in items[:5]: m.encode(ENC, [t], _loaded=(tok, fp)); m.encode(ENC, [t], _loaded=(tok, q))
raw = {"fp32": [], "int8": []}
print("load average at start:", [round(x, 1) for x in os.getloadavg()], flush=True)
for rep in range(REPS):
    for i, t in enumerate(items):
        order = (("fp32", fp), ("int8", q)) if (i + rep) % 2 == 0 else (("int8", q), ("fp32", fp))
        for name, mod in order:
            s = time.perf_counter(); m.encode(ENC, [t], _loaded=(tok, mod)); raw[name].append((time.perf_counter() - s) * 1000)
    print(f"rep {rep + 1}/{REPS}: fp32 median {np.median(raw['fp32'][-N:]):.1f} ms, int8 median {np.median(raw['int8'][-N:]):.1f} ms", flush=True)
rng = np.random.default_rng(1)
def boot_mean(x, B=10000):
    x = np.asarray(x); return np.percentile([rng.choice(x, len(x)).mean() for _ in range(B)], [2.5, 97.5])
a, b = np.array(raw["fp32"]), np.array(raw["int8"]); d = b - a
out = {"n_calls_each": len(a), "load_end": [round(x, 1) for x in os.getloadavg()]}
for name, x in (("fp32", a), ("int8", b)):
    lo, hi = boot_mean(x); q1, q2, q3 = np.percentile(x, [25, 50, 75])
    out[name] = dict(mean=float(x.mean()), mean_ci=[float(lo), float(hi)], median=float(q2), iqr=[float(q1), float(q3)])
    print(f"{name}: mean {x.mean():.1f} ms (95% {lo:.1f} to {hi:.1f}) | median {q2:.1f} ms (IQR {q1:.1f} to {q3:.1f})")
lo, hi = boot_mean(d); out["int8_minus_fp32_mean"] = dict(mean=float(d.mean()), ci=[float(lo), float(hi)])
print(f"int8 minus fp32, paired mean: {d.mean():+.1f} ms (95% {lo:+.1f} to {hi:+.1f})")
Path("data/results/06_encoder_latency_probe.json").write_text(json.dumps(dict(out, raw=raw), indent=1))
