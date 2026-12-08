"""Alternative small models on the 200-message Meridian routing gate: Wilson intervals and paired exact McNemar against Qwen3-1.7B Q4_K_M."""
import json, math, os
from math import comb
D = os.path.dirname(os.path.abspath(__file__)) + "/raw"
test = json.load(open(os.path.expanduser("~/deterministic-ai-workshop/gguf_levels/triage_test.json")))["test"]
lab = {r["id"]: r["label"] for r in test[:200]}
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z*z/n; c = p + z*z/(2*n); h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return 100*(c-h)/d, 100*(c+h)/d
def load(f): return json.load(open(f"{D}/{f}"))
S = {"Qwen3-1.7B Q4_K_M (lab model)": load("preds_Qwen3-1.7B-own-Q4_K_M.gguf.json"),
     "Granite 4.1 3B Q4_K_M": load("preds_granite-4.1-3b-Q4_K_M.gguf.json"),
     "Ministral 3 3B Q4_K_M": load("preds_Ministral-3-3B-Instruct-2512-Q4_K_M.gguf.json")}
ok = {k: {i: p[i] == lab[i] for i in lab} for k, p in S.items()}
for k in S:
    c = sum(ok[k].values()); lo, hi = wilson(c, 200); print(f"{k}: {c}/200 = {c/2:.1f}%  Wilson {lo:.1f} to {hi:.1f}")
base = "Qwen3-1.7B Q4_K_M (lab model)"
for k in list(S)[1:]:
    b = sum(ok[k][i] and not ok[base][i] for i in lab); c = sum(ok[base][i] and not ok[k][i] for i in lab)
    n = b + c; p = min(1, 2*sum(comb(n, j) for j in range(0, min(b, c)+1))/2**n) if n else 1
    print(f"{k} vs Qwen3-1.7B: only-alt-right {b}, only-Qwen-right {c}, exact McNemar p = {p:.2g}")
