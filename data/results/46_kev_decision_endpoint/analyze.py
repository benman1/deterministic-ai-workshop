"""Summarize Kev-4B runs: accuracy with Wilson intervals, latency, flips."""
import json
import math
import statistics
import sys

d = sys.argv[1] if len(sys.argv) > 1 else "raw"


def load(name):
    try:
        return {r["id"]: r for r in map(json.loads, open(f"{d}/{name}"))}
    except FileNotFoundError:
        return None


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


runs = {k: load(k + ".jsonl") for k in
        ["metal_original", "metal_reversed", "metal_reworded",
         "cpu_original"]}
for name, r in runs.items():
    if not r:
        continue
    n = len(r)
    k = sum(x["choice"] == x["label"] for x in r.values())
    lo, hi = wilson(k, n)
    ms = sorted(x["ms"] for x in r.values())
    p95 = ms[min(n - 1, math.ceil(0.95 * n) - 1)]
    b = [x for x in r.values() if x["boundary"]]
    kb = sum(x["choice"] == x["label"] for x in b)
    print(f"{name:15} {k}/{n} = {k/n:.3f} (Wilson {lo:.3f}-{hi:.3f}); "
          f"boundary {kb}/{len(b)}; median {statistics.median(ms):.0f} ms,"
          f" p95 {p95:.0f} ms; tokens median "
          f"{statistics.median(x['tokens'] for x in r.values())}")

base = runs["metal_original"]
for other in ["metal_reversed", "metal_reworded", "cpu_original"]:
    o = runs[other]
    if not (base and o):
        continue
    ids = [i for i in base if i in o]
    flips = [i for i in ids if base[i]["choice"] != o[i]["choice"]]
    fix = sum(o[i]["choice"] == o[i]["label"] for i in flips)
    brk = sum(base[i]["choice"] == base[i]["label"] for i in flips)
    dp = [abs(base[i]["probabilities"][base[i]["choice"]]
              - o[i]["probabilities"][base[i]["choice"]]) for i in ids]
    margins = []
    for i in flips:
        p = sorted(base[i]["probabilities"].values(), reverse=True)
        margins.append(p[0] - p[1])
    print(f"metal_original vs {other}: {len(flips)} of {len(ids)} top "
          f"answers changed ({len(flips)/len(ids):.1%}); "
          f"{brk} were right before, {fix} right after; median |dp| on "
          f"the first choice {statistics.median(dp):.3f}, max "
          f"{max(dp):.3f}; flipped margins "
          f"{sorted(round(m, 2) for m in margins)}")

# confidence vs accuracy on the CPU run, for the cascade threshold
c = runs["cpu_original"] or base
for t in (0.5, 0.7, 0.9):
    keep = [x for x in c.values()
            if x["probabilities"][x["choice"]] >= t]
    if keep:
        k = sum(x["choice"] == x["label"] for x in keep)
        print(f"top prob >= {t}: keeps {len(keep)}/{len(c)}, "
              f"{k}/{len(keep)} correct")

# CPU latency: llama.cpp's own threads put the load average at 6 to 9,
# so messages timed at a 1-minute load of 10 or more shared the CPU with
# another program and are left out of the latency figure.
cpu = runs["cpu_original"]
if cpu:
    clean = sorted(x["ms"] for x in cpu.values() if x["load1"] < 10)
    print(f"CPU latency, {len(clean)} of {len(cpu)} messages at load < 10:"
          f" median {statistics.median(clean):.0f} ms, range "
          f"{clean[0]:.0f} to {clean[-1]:.0f} ms")
    same = sum(cpu[i]["choice"] == base[i]["choice"] for i in cpu)
    dp = max(abs(cpu[i]["probabilities"][cpu[i]["choice"]]
                 - base[i]["probabilities"][cpu[i]["choice"]]) for i in cpu)
    print(f"CPU vs Metal: same top answer on {same} of {len(cpu)}, "
          f"largest probability difference {dp:.3f}")

keep = [x for x in base.values() if x["probabilities"][x["choice"]] >= 0.7]
k = sum(x["choice"] == x["label"] for x in keep)
lo, hi = wilson(k, len(keep))
print(f"Metal, top prob >= 0.7: {k}/{len(keep)} correct "
      f"(Wilson {lo:.3f}-{hi:.3f}); {len(base) - len(keep)} escalated")
