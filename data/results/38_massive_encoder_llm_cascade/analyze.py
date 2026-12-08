"""Probe 38 analysis. Run: python analyze.py (needs data.json, probs_<lang>.npz, llm_answers.jsonl in this directory)."""
import json, math, random
import numpy as np
from pathlib import Path
from scipy.stats import binomtest
H = Path(__file__).parent
D = json.loads((H / "data.json").read_text()); INTENTS = D["intents"]; IDX = {k: i for i, k in enumerate(INTENTS)}
LOC = D["locales"]
ans = {}; meta = {}
for j in map(json.loads, (H / "llm_answers.jsonl").read_text().splitlines()):
    ans[(j["lang"], j["id"])] = j["answer"]; meta.setdefault(j["lang"], []).append(j)

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(max(p * (1 - p) / n + z * z / (4 * n * n), 0)); return (c - h) / d, (c + h) / d
def fmt(k, n): lo, hi = wilson(k, n); return f"{100*k/n:5.1f}% ({100*lo:.1f}-{100*hi:.1f})"
rng = np.random.default_rng(0)
rows = {}
print("language | n | arm | correct | accuracy (Wilson 95%) | LLM calls per 1,000")
for l in LOC:
    test = D[l]["test"]; ids = [i for i, _, _ in test]
    have = [k for k, i in enumerate(ids) if (l, i) in ans]
    if not have: continue
    y = np.array([IDX[test[k][2]] for k in have]); n = len(have)
    z = np.load(H / f"probs_{l}.npz"); P = z["test"][have]; P6 = z["test600"][have]; Pdev = z["dev"]
    enc = P.argmax(1); top = P.max(1); enc6 = P6.argmax(1)
    llm = np.array([IDX.get(ans[(l, ids[k])], -1) for k in have]); invalid = int((llm == -1).sum())
    thr = np.quantile(Pdev.max(1), 0.30); esc = top < thr
    casc = np.where(esc, llm, enc)
    r = dict(n=n, encoder=int((enc == y).sum()), encoder600=int((enc6 == y).sum()), llm=int((llm == y).sum()), cascade30=int((casc == y).sum()),
             esc_rate=float(esc.mean()), invalid=invalid)
    # random escalation at same count
    k = int(esc.sum()); rr = []
    for _ in range(200):
        m = np.zeros(n, bool); m[rng.choice(n, k, replace=False)] = True; rr.append((np.where(m, llm, enc) == y).sum())
    r["random30_mean"] = float(np.mean(rr))
    # paired encoder vs llm
    a = (enc == y); b = (llm == y); only_enc = int((a & ~b).sum()); only_llm = int((~a & b).sum())
    r["mcnemar_p"] = binomtest(only_enc, only_enc + only_llm, 0.5).pvalue if only_enc + only_llm else 1.0
    r["only_enc"], r["only_llm"] = only_enc, only_llm
    diffs = []
    for _ in range(2000):
        s = rng.integers(0, n, n); diffs.append(a[s].mean() - b[s].mean())
    r["diff_enc_minus_llm"] = float(a.mean() - b.mean()); r["diff_ci"] = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
    # curve
    order = np.argsort(top); curve = {}
    for rate in (0.1, 0.2, 0.3, 0.4, 0.5):
        m = np.zeros(n, bool); m[order[:int(round(rate * n))]] = True; curve[rate] = int((np.where(m, llm, enc) == y).sum())
    r["curve"] = curve
    cs = meta[l]; r["cost_usd"] = float(sum(c.get("cost_usd") or 0 for c in cs)); r["calls"] = len(cs); r["mean_seconds"] = float(np.mean([c["seconds"] for c in cs]))
    rows[l] = r
    for arm, v, calls in [("encoder (full labels)", r["encoder"], 0), ("encoder600 (10 per intent)", r["encoder600"], 0), ("llm zero-shot", r["llm"], 1000),
                          ("cascade, 30th pct of dev", r["cascade30"], round(1000 * r["esc_rate"])), ("random escalation, same count", r["random30_mean"], round(1000 * r["esc_rate"]))]:
        print(f"{l} | {n} | {arm} | {v:.0f} | {fmt(round(v), n)} | {calls}")
    print(f"{l} | encoder minus llm {100*r['diff_enc_minus_llm']:+.1f} pts (bootstrap {100*r['diff_ci'][0]:+.1f} to {100*r['diff_ci'][1]:+.1f}); only encoder right {only_enc}, only llm right {only_llm}, exact McNemar p {r['mcnemar_p']:.3f}; invalid LLM replies {invalid}; escalated on test {100*r['esc_rate']:.1f}%; cost ${r['cost_usd']:.3f} for {r['calls']} calls, {r['mean_seconds']:.1f} s each")
    print(f"{l} | curve (correct out of {n} at escalation 10..50%): {[curve[x] for x in curve]}")
json.dump(rows, open(H / "results.json", "w"), indent=1)
if len(rows) == 5:
    acc = lambda a: np.mean([rows[l][a] / rows[l]["n"] for l in LOC if l != "en-US"])
    for a in ("encoder", "llm"):
        print(f"gap en minus mean of de fr es it, {a}: {100*(rows['en-US'][a]/rows['en-US']['n'] - acc(a)):+.1f} pts")
